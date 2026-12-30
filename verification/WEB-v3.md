# Reader v3 verification · 2026-12-30

The revised bilingual prefaces and chapter map are included in the offline reader. The HTML produced by a separate extracted source build with Node.js 24.24.0 and a clean cached npm installation matched the tested page byte for byte. The SHA-256 digest was 8e5d2375379d32bcb730e48bf2c744d2ba1f671da93b04b68464e804c6993969.

## Reader

The 47 theory chapters, 109 engineering problems, topic registry, figure registry and accompanying programs were compared with the supplied bilingual HTML. Only the two prefaces changed within the article collection. Both sets of chapter sources, the examples, lab, original plates and figure scripts were also compared with the prior source release.

A separate instrumented copy was created with `node tools/browser-check.mjs`. Open `output/check.html` locally after building to reproduce. The diagnostic script is excluded from the distribution HTML.

| Viewport width in CSS pixels | Routes passed | Errors | Warnings |
| --- | ---: | ---: | ---: |
| 1348 | 312 / 312 | 0 | 0 |
| 375 | 312 / 312 | 0 | 0 |

Each language mounted 241 figures. Each had 1,118 listings matching the source text, including 452 labeled tests, 302 inline citations and 457 answers initially closed. The browser checks cover figure mounts, visible controls, page overflow, code text, answer states, link destinations, explanations and score levels. They do not exhaust all control combinations. Numerical plot tests covered 2,868 parameter cases, 28 reference assertions, 348 mounts or resets and 1,242 simulated control events.

## Relationships

The defaults contain 296 distinct topics. Every chapter was compared to each of the other 155 chapters. The 24,180 ordered pairs produced 774 displayed links. There are 151 pages with five links, four with four, and one with three. Every page is reachable from every other page with the shipped scores. The links include 369 directions for which neither direction had a prewritten note.

The Node tests recomputed the ranking from four full matrices, checked the transposes and input validation, and constructed a new match. In the browser a synthetic JSON fixture produced zero links for Q15 and then a single new link to Q87. Invalid JSON and a missing ID both preserved the prior map. Language switching, reset, and loading the default file were checked. A manual check confirmed default file download and that Q15 kept the same recommendations at the question, implementation and references. T15 to Q38 displays 0.698 at level 2.

The earlier Python run reports belong to v2 and the original manuscripts. Those programs have not changed and were not re-executed for this map revision. See WEB-v2.md for historical results. No remote workflow ran and no site was published.

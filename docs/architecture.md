# Architecture and implementation notes

Interactive browser tool for visualizing CUTLASS CuTe layouts, TV layouts, and layout operations.

## File structure

```
index.html     Minimal HTML shell — <header>, tab bar, <script> tags, and init
style.css      All CSS (no dynamic values, purely static)
cute.js        CuTe layout math, parser, and color utilities (pure logic, no DOM)
layout.js      Port of python/pycute/layout.py + int_tuple.py, plus raked_product / make_layout_tv
ui.js          Shared UI infrastructure: SVG builders, tab framework, URL import/export,
               and shared helpers (showErr, layoutInputField, statusDivs, ...)
tests/         Differential tests against CuTeDSL — see "Testing" below. `npm test`.
tabs/
  layout.js    "Layout" tab — generateLayoutTabContent + renderLayout + state + helpers
  tv.js        "TV Layout" tab
  swizzle.js   "Swizzle" tab — BASICS scope; two stacked grids (base + Swizzle<B,M,S> applied), bottom cells show "a → b"
  composition.js   "Composition & Complement" tab (with complement-toggle)
  complement.js    Standalone "Complement" tab
  divide.js        "Logical Divide" tab
  zipped.js        "Zipped / Tiled / Flat Divide" tab (dropdown picks result form)
  local_tile.js    "local_tile" tab — `zipped_divide` + a slice. Greys out everything the coord
                   did NOT select, one colour per surviving tile. Takes the optional `proj`
                   (`(1, x, 1)`), which dices tiler and coord first. Prefix `lt`.
  product.js       "Logical Product" tab
  zipped_product.js "Zipped / Tiled / Flat Product" tab (single-layout tiler, dropdown picks result form)
  blocked_product.js "Blocked Product" tab (rank-preserving matrix tiling)
  raked_product.js  "Raked Product" tab (block-interleaved, scattered)
  make_copy_atom.js     "make_copy_atom" tab (COPY scope) — mirrors cute.make_copy_atom(op, dtype,
                        num_bits_per_copy). Section 1 picks the Op and shows its CONSTRUCTOR params;
                        section 2 takes make_copy_atom's own arguments. Two visualizations, chosen by
                        `MCA_OPS[key].kind`: the SIMT Ops draw one 1xN value grid, the three
                        `warp.LdMatrix*` Ops draw the src/dst TV layouts over the atom's tile.
                        Presets are filtered to the selected Op. Prefix `mca`.
  make_tiled_copy.js    "make_tiled_copy" tab (COPY scope) — the PRIMITIVE constructor: you supply
                        layout_tv and Tiler_MN directly. Also holds everything shared with the
                        make_tiled_copy_tv tab (mtcAtomSection/mtcReadAtom, mtcVizSection,
                        mtcBuildTileLookup, mtcCoverageCheck, mtcVectorizationCheck, mtcRenderTileViz,
                        mtcRenderThreadPanel, mtcReadHighlight, setMtcMode) — prefix `mtc`.
  make_tiled_copy_tv.js "make_tiled_copy_tv" tab (COPY scope) — the DERIVED constructor: thr_layout
                        + val_layout in, (layout_tv, Tiler_MN) out, then the same viz — prefix `mtv`.
  make_tmem_copy.js     "make_tmem_copy" tab (COPY scope) — tcgen05.make_tmem_copy over a TMEM tensor
                        layout. tmcComputeCopy ports C++ make_cotiled_copy with the TMEM atom map;
                        draws the atom (shared mcaTmemPaneHTML) and the tiled copy as SRC/DST
                        pairs; TMEM cells use TMEM_WARP_BG, one violet shade per warp. Prefix `tmc`.
  make_tiled_tma_atom.js "make_tiled_tma_atom" tab (COPY scope) — the TMA atom for
                        `cpasync.CopyBulkTensorTileG2SOp` (num_multicast fixed at 1). Ports the C++
                        pipeline in include/cute/atom/copy_traits_sm90_tma.hpp; draws the box over the
                        CTA tile (SRC) against SMEM (DST), the cuTensorMapEncodeTiled argument list,
                        and the returned coordinate tensor. Self-contained — shares nothing with the
                        mtc/mtv tabs but ui.js's copy panes. Prefix `tma`.
  make_mma_atom.js      "make_mma_atom" tab (MMA scope) — mirrors cute.make_mma_atom(op) for the three
                        DENSE `cute.nvgpu.warp` WarpMmaOp subclasses. Draws the A/B/C operand fragments as
                        three TV grids over three DIFFERENT tiles — (M,K), (N,K), (M,N). A lookup
                        TABLE, not a derivation: CUTLASS defines these as hand-written MMA_Traits
                        specializations. Prefix `mma`.
  make_tiled_mma.js     "make_tiled_mma" tab (MMA scope) — mirrors
                        cute.make_tiled_mma(op_or_atom, atom_layout_mnk, permutation_mnk). Reuses
                        make_mma_atom's section 1 (MMA_WARP_OPS / mmaWarpAtom / mmaSyncControls,
                        which takes an id prefix for this reason) and adds the two tiling arguments.
                        Draws SIX grids in two rows: atom_layout_mnk applied on top, the permuted
                        TiledMMA below. A port of TiledMMA::thrfrg_A/B/C, not a table. Prefix `mtm`.
  retile.js            "retile" tab (Copy scope) — port of TiledCopy.retile and existing RMEM views.
  make_tiled_copy_ab.js "make_tiled_copy_A / B / C" tab (Copy scope) — matched CopyAtom and
                        TiledMMA operand layouts, SRC/DST above and MMA/reference below.
                        Reuses partition and MMA render helpers. Prefix `mcab`.
  partition_abc.js      "partition_A / B / C" tab (MMA scope) — the ThrMMA slice. The MMA
                        twin of partition_sd, same three levels. Ports `thrfrg_A/B/C` +
                        `partition_A/B/C` from mma_atom.hpp by reusing `mtmThrfrg` /
                        `mtmComputeTiledMma` with a TENSOR instead of one tile, and
                        `mtmOperandGrid` / `mtmBuildSVG` for grid 1. Prefix `pabc`.
  partition_shape_abc.js "partition_shape_A / B / C" tab (MMA scope) — TiledMMA.partition_shape_X:
                        the thread- and stride-free shape of a partition. Reuses
                        `mtmComputeTiledMma` for mode 0 and `pabcMakeFragment` for
                        make_fragment_X(shape). Prefix `pshp`.
  make_fragment_abc.js  "make_fragment_A / B / C" tab (MMA scope) — one warp MMA
                        thread's register words from an already partitioned
                        operand layout. Reuses `pabcMakeFragment`. Prefix `mfrag`.
  partition_sd.js       "partition_S / partition_D" tab (COPY scope) — the ThrCopy slice.
                        Decodes a TiledCopy URL via shared `mtcDecodeURL`, takes a thread index
                        and the tensor, and
                        ports `tidfrg_S/D` + `tile2thrfrg` from copy_atom.hpp. Draws three
                        grids, one per level: a thread's work in one tile, the tile over the
                        (M,N) plane, and that plane over the untiled modes. Prefix `psd`.
  tma_partition.js      "tma_partition" tab (COPY scope) — CuTe's "VectorCopy Partitioner"
                        (copy_traits_sm90_tma.hpp:1409). Splits mode 0 of every tensor into
                        (TMA, TMA_Iter) using the atom's NumValSrc for the chunk size and the SMEM
                        layout for the ORDER. Inputs mirror the real signature — atom, cta_coord,
                        cta_layout, smem_tensor, gmem_tensor — with the tensors given pre-grouping
                        and `group_modes(x, 0, 2)` applied here, as the caller does. Draws tAsA and
                        tAgA as two stacked layouts — NOT copy panes; it moves nothing. Prefix `tp`.
```

## Dependency graph

```
cute.js   (standalone, zero DOM references)
layout.js (pycute port; uses its own globals, overlaps harmlessly with cute.js on `product`/`crd2idx`)
          ⚠ layout.js loads AFTER cute.js, so on a name clash layout.js WINS, silently. A new
            global in cute.js must not collide with anything in layout.js — `crd2crd` already
            cost one debugging round (cute.js's basis evaluator is named `crd2basis` for this
            reason). Grep both files before adding a global.
  ↓
ui.js     (shared UI infra; depends on cute.js and layout.js globals; touches DOM)
  ↓
tabs/*.js (each tab depends on ui.js shared helpers and on cute.js / layout.js)
  ↓
<inline init script at end of index.html>  addOuterTab() + applyKeyParam(firstTabId)
```

Load order is enforced by the `<script>` tags at the bottom of `index.html`: cute.js, layout.js, ui.js, then every `tabs/*.js`, then the inline init script.

No module system — all functions are plain globals on `window`. The `onclick` attributes in the HTML templates reference those globals.

## What lives where

### cute.js — math / parser / colors
- **Layout arithmetic**: `product`, `productEach`, `unflatten`, `crd2idx`, `layoutAt`, `evalLayoutFlat`, `evalModeAt`, `autoStride`
- **Parser**: `parseValue`, `topLevelColon`, `topLevelCompose`, `parseLayout(str, opts)` — accepts `shape:stride` with `:` at top level only; rejects colons inside parens
- **Coordinate (basis) layouts**: `makeBasis`, `isBasis`, `hasBasisStride`, `basisRank`, `crd2basis`, `basisAt` — CuTe's scaled-basis strides (`k@i`), the thing TMA and identity/predication tensors need. Opt-in: `parseLayout(str, { basis: true })`; without the flag a `k@i` stride or an `<origin> o <layout>` prefix throws, so every other tab keeps its "strides are integers" assumption instead of silently producing NaN
- **Colors**: `BW_COLORS`, `TV_COLORS`, `HIGHLIGHT_COLORS`, `TV_DISABLED_FG`, `colorBW`, `colorTV`, `colorHighlight`, `textOnBG`

### layout.js — pycute port + CuTe helpers
Port of `python/pycute/int_tuple.py` and `python/pycute/layout.py`, plus a few helpers ported from `include/cute/layout.hpp` and `python/CuTeDSL/cutlass/cute/core.py`.
- **Int tuple helpers**: `is_int`, `is_tuple`, `flatten`, `product`, `prefix_product`, `crd2idx`, `idx2crd`, `shape_div`, `slice_`, `has_none`
- **Layout class**: `new Layout(shape, stride)`, `.call(...args)`, `.mode(i)`, `.rank()`, `.size()`, `.cosize()`
- **Layout functions**: `make_layout`, `coalesce`, `filter`, `composition`, `complement`, `right_inverse`, `left_inverse`, `logical_divide`, `logical_product`, `zipped_divide`, `tiled_divide`, `zipped_product`, `tiled_product`, `slice_and_offset`
- **Extra**: `product_each`, `zip_tuple`, `zip_layouts`, `append_layout`, `raked_product`, `make_layout_tv`, `isBijective`

### Coordinate (TMA / basis-strided) layouts in layout operations

A coordinate tensor's strides are scaled basis elements (`1@0`), so its codomain is a *coordinate*,
not a 1-D offset. CuTe supports exactly the operations that only ever **scale and add** such strides,
and rejects the ones that need them **ordered**. The split is not a matter of taste — it falls out of
two lines in `include/cute/layout.hpp`:

| op | basis-strided A? | why |
|---|---|---|
| `composition(A, B)` | **yes** | lhs strides are only multiplied (`composition_impl:1049`) |
| `logical_divide`, `zipped`/`tiled`/`flat_divide` | **yes** | `= composition(A, (tiler, complement(TILER)))` — complement is of the **tiler**, never of A (`:1562`) |
| `local_tile` | **yes** | `zipped_divide` + a slice |
| `coalesce`, `filter`, `slice_` | **yes** | compare strides for equality only |
| `complement(A)` | **no** | does `min(stride)` and `min_stride / result_stride` (`:1199-1202`) |
| `right_inverse` / `left_inverse` | **no** | sorts by stride |
| `logical_product` and every product variant | **no** | `= (A, composition(complement(A), B))` (`:1656`) |

`layout.js` implements this with `stride_mul` / `stride_eq` / `stride_is_zero` / `has_basis_stride`,
and `reject_basis(op, layout)` guards `complement`, `right_inverse` and `left_inverse` — so the product family fails
with the *reason* rather than producing NaN. `composition`'s only two contacts with A's strides are
`stride_mul` calls; everything else in it is integer arithmetic on B's side.

Verified by differential test: for `A = (32,64):(1@0,1@1)` against the integer `(32,64):(1,32)`
describing the same map, all 2048 points agree after `composition`, `logical_divide`,
`zipped_divide`, `tiled_divide`, `flat_divide` and `coalesce`.

**Every tab whose operation CuTe defines for basis strides accepts them**: Layout, Composition,
Logical Divide, Zipped / Tiled / Flat Divide, Local Tile. The rule for adding another is simply
whether the op appears in the "yes" half of the table above; if it does, pass `{ basis: true }` to
`parseLayout` and the rest already works.

The grid builders do the heavy lifting, so tabs mostly did not need per-cell changes. `basisNdimOf(stride)`
returns the output rank (0 for ordinary strides) and `cellValueAt(shape, stride, m, n, nd, origin)`
returns `{ label, key }` — a tuple label coloured by output axis 0, or an integer offset.
`buildLayoutSVG`, `buildTiledLayoutSVG` and `buildHighlightedLayoutSVG` all route through it;
`buildGridSVG` additionally accepts coordinate *cells*, since composing a coordinate layout produces
coordinates. `formatLayoutStr` prints `k@i` (it used to throw `x.map is not a function` on them —
every tab that prints a layout string goes through it).

Two things that are NOT free and had to be handled per tab:
- **Composition's tiler branch** sums per-mode contributions (`r0Vals[i] + r1Vals[j]`). For a
  coordinate layout that is a componentwise vector sum, so the tab carries `modeVal` / `addVals`
  helpers that switch on `aNd`.
- **Composition's complement toggle** computes `complement(R, size(A))`, which is undefined here. The
  button is `disabled` with the reason in its label rather than left to throw from three frames down.

Tilers stay ordinary in every case — `complement()` is taken *of the tiler*, so a basis-strided tiler
would be undefined even where a basis-strided A is fine.

### Coordinate layouts in the Layout tab

The Layout tab is the ONE tab that passes `{ basis: true }` to `parseLayout`. It accepts:

```
(4, 5):(1@0, 1@1)          identity — coord in, same coord out
(3, 4):(1@1, 1@0)          transpose — i@1 + j@0 = (j,i)
(8, 8):(4@0, 1@1)          scaled basis
(2, 2) o (4, 4):(1@0,1@1)  CuTe's coordinate-tensor printout, origin included
(3, 4):(1@0, 3@0)          every stride on axis 0 == an ordinary layout
```

`buildBasisLayoutSVG` (ui.js) draws these: each cell shows the COORDINATE it maps to, coloured by
output axis 0 so identity gives horizontal bands and a transpose gives vertical ones. The `origin`
from the `o` prefix is added to every cell — it is the iterator's value, the constant `slice_and_offset`
accumulates and a layout structurally cannot hold. Bijectivity / `right_inverse` are skipped for these,
since there is no 1-D offset to invert. Nested bases (`k@i@j`) are rejected with a clear message: they
produce hierarchical coordinates this 2-D grid cannot draw.

### ui.js — shared UI infrastructure only
- **SVG builders**: `buildLayoutSVG`, `buildTVSVG`, `buildHighlightedLayoutSVG`, `buildGridSVG`, `buildColoredLayoutSVG`, `errSVG`
- **`buildTVSVG`'s `opts` (9th arg)** — `{ dimTids, cellIndex }`. `dimTids` is a Set of thread ids
  drawn in `TV_DISABLED_FG` (translucent, so it stays legible over the live thread's hue): threads the
  layout maps but whose contribution the instruction **discards**. Several disabled threads aliasing
  onto a live one is *broadcast*, not a collision, so the red multi-claim stroke fires only when two
  **enabled** threads claim a cell — get this wrong and every `ldmatrix.x1` cell looks like an error.
  `cellIndex(m, n)` overrides the `value` overlay, which defaults to the col-major flat position;
  a tile that is row-major in its own codomain (the ldmatrix atom) must pass its own or the overlay
  prints a number that is not the layout's output. `cellTextSVG`'s `fg` accordingly accepts an array
  parallel to `lines`, which is what lets one cell mix live and disabled entries.
- **Drawing ACROSS cells**: `buildColoredLayoutSVG`'s `opts.overlay(geom)` returns raw SVG appended after the cells, with `geom = { cs, margin, W, H, M, N }`. A tile boundary is a *line*, not a property of the cells beside it — faking one with per-cell strokes gives a doubled, fuzzy edge. `tma_partition` uses it for its red tile outlines.
- **SVG helpers**: `cellSize`, `svgFitStyle`, `cellTextSVG`, `buildCellLines`, `toModeSet`
- **Layout visualization component**: `layoutVisualization(...)` owns the frame, title, nested SVG host, combinable label buttons, and standalone zoom button. `layoutVisualizationControls(...)` is the same control strip for specialized frames. Tabs supply stable host/group/title IDs, a mode-change handler, optional content before the grid, and their existing state. BASICS Layout, Index, Swizzle, SMEM utilities, and ordinary algebra panes reuse it.
- **Layout view rendering**: `renderLayoutVisualization(...)` selects ordinary or scaled-basis rendering, supports slice offsets, swizzles, colors and value-label transforms, synchronizes buttons, and reapplies zoom. Specialized overlays can supply an already-built SVG while sharing the same lifecycle. `toggleLayoutVisualizationMode(...)` owns the at-least-one-label rule. Constructor math and tab/session state stay outside this component.
- **Zoom**: `applyZoomState`, `toggleZoom`
- **A `.viz-box` MUST wrap its SVG host in an inner `div[id]`** — `<div class="viz-box"><div
  id="${id}-x-svg"></div></div>`, never `<div class="viz-box" id="${id}-x-svg">`. This is
  structural, not cosmetic. `attachVizFullscreenButtons` appends the ⛶ button to the **viz-box**,
  while every render does `getElementById(hostId).innerHTML = svg` — so if the host *is* the
  viz-box, the host is the button's parent and the first render deletes it. `addOuterTab` calls
  `attachVizFullscreenButtons` **before** `renderAllTabs`, so such a button never survives long
  enough to be seen. The helper's own guard is a silent `return` when it finds no descendant
  `div[id]`, which is how the `partition_*` tabs shipped with no fullscreen button on any of
  their panels. `dom_smoke` now asserts the shape for every
  `.viz-box` in the generated markup, so this cannot recur quietly.
- **Fullscreen + export**: `attachVizFullscreenButtons`, `viewFullscreen`, `closeFullscreen`,
  `downloadSVG`, `watermarkSVGMarkup`, `vizFilename`, `SVG_WATERMARK`. The overlay carries a
  **Download SVG** button under `× Close (Esc)`, and it is the only place *every* viz can be exported
  from — the per-tab headers only carry their own button in five places. `vizFilename` derives the
  name there (`ot1-mtc-src-svg` -> `cute-mtc-src.svg`), since the overlay has no hand-written one.
- **Every download is watermarked** with `SVG_WATERMARK`. `watermarkSVGMarkup` works on the MARKUP,
  not the DOM, so it is pure (pinned in `tests/unit.js`) and so the file cannot inherit the on-screen
  `style` — `svgFitStyle` writes `max-height:70vh` for a tall grid, which is meaningless in a file.
  The opening tag is rebuilt with `viewBox` plus explicit `width`/`height`, which is what makes the
  export a well-formed standalone SVG. Two decisions worth keeping: the watermark gets its **own band
  above** the diagram rather than being drawn over the top-left cells (every builder starts its grid
  at `(margin, margin)` with `margin` = one cell, so the only free space up there is a single cell
  square — far too narrow for a 57-character URL, and spilling out of it would cover the column
  labels or the first row); and when the text does not fit the width, the **canvas widens** rather
  than the font shrinking below a 9px floor or the text clipping — at that floor the URL needs
  ~330px, wider than a 4x4 grid's entire 280px canvas. Malformed or degenerate input comes back
  untouched rather than mangled.
- **Copy SRC/DST panes**: `COPY_OP_MOVES`, `copyMoveField`, `syncCopyMoves`, `copyMove`, `setCopyMove`, `updateCopyPaneTitles`, `COPY_PANE_PREFIXES`, `initCopyPanes`, `copyDirButtons`, `copyPanes`, `setCopyDir`, `copyDir`, `toggleCopyZoom` — the side-by-side view shared by all four Copy tabs. Both SVGs are always in the DOM; `data-dir` on `.copy-panes` decides visibility, so SRC/DST/BOTH is pure CSS and needs no re-render. In BOTH mode the panes are equal flex children, which halves each SVG's width while `width:100%;height:auto` preserves its ratio. Note `attachVizFullscreenButtons` iterates **every** `.viz-box` inside a `.comp-viz-item`, not just the first — the Copy tabs put two panes in one item, and taking the first left DST without a button.
  **Memory-space badges** use `memorySpaceBadge` / `setMemorySpaceBadge` and one CSS palette keyed by `data-space`: GMEM blue, SMEM green, RMEM amber, TMEM violet. `updateCopyPaneTitles` sets the Copy badges from the selected legal move; `partition_sd` names the currently selected S or D tensor on each of its three grid titles and updates on side or move changes. These badge colors identify storage only. SVG cell colors continue to encode thread/value ownership and stay comparable across spaces. The current `make_mma_atom` and `make_tiled_mma` Ops are warp MMA, so all A/B/C fragment titles read **RMEM**. Do not infer an MMA fragment's space from its source tensor or hard-code RMEM when Hopper/Blackwell Ops are added: use the Op's actual operand/accumulator storage. `partition_abc` takes an arbitrary tensor layout without a memory-space input, so its partition grids do not claim a storage space.
  **Not every Copy tab has panes.** `tma_partition` stacks two results and `partition_sd` draws one
  side at a time, so neither declares `-src-space` / `-dst-space`. `copyPanes(id, p)` registers its
  prefix in `COPY_PANE_PREFIXES` as the markup is generated, and `updateCopyPaneTitles` returns early
  for a prefix that is not in it — answering from the registry rather than probing for an element,
  because an id no template declares is exactly what `dom_smoke` flags and that should stay a real
  signal. Constructor tabs initialize their movement selectors through `initCopyPanes`; partition_S/D
  initializes its selector from the decoded CopyOp during render, without an Op input field.
- **One atom renderer, three tabs**: `simtAtomPaneHTML(side, layoutStr, elements, dtype)` draws the
  `(1, N):(0, 1)` value strip. `make_copy_atom` uses it for its panes; `make_tiled_copy` /
  `make_tiled_copy_tv` draw the SAME strip in a `comp-viz-item` **above** their tile viz, so the unit
  and the tiling of that unit are visible together. Every cell is `colorTV(0)` — the colour T0's first
  invocation gets in the tile grid below — so the two pictures line up rather than merely coexist.
  The atom panes use prefix `<p>-atom` and have no movement picker of their own; `mtcReadAtom` calls
  `updateCopyPaneTitles(tabId, '<p>-atom', p)` so they follow the tab's selection. `mtcClearPanes`
  clears both pairs, since a stale atom strip over a blank tile would read as "the atom is fine, the
  tiling failed".
- **One Op table, three pickers**: `SIMT_COPY_OPS` + `simtCopyOpOptions(sel)`. Every Op whose Atom is
  `ThrID = 1:0` with `ValLayoutSrc == ValLayoutDst == (1, N):(0, 1)` — `CopyUniversalOp`,
  `cpasync.CopyG2SOp`, and the four directional `CopyG2ROp` / `CopyR2GOp` / `CopyS2ROp` / `CopyR2SOp`.
  `make_copy_atom` spreads it into `MCA_OPS` (adding `kind: 'simt'`); `make_tiled_copy` /
  `make_tiled_copy_tv` alias it as `MTC_OPS`, and `mtcAtomSection` generates its `<option>`s from it.
  It lives in ui.js **because the duplication had already drifted** — the four directional Ops were
  added to `make_copy_atom`'s private table and silently did not appear in the other two tabs. Adding
  an Op here now offers it in all three with no template edit. `MTC_OPS` stays the SIMT table; the
  warp-collective ldmatrix / stmatrix Ops reach the tiled tabs through `MTC_WARP_OPS` instead (see
  "Warp-collective atoms in make_tiled_copy / make_tiled_copy_tv"), because they are a second atom
  shape, not another SIMT entry.
- **Memory movement is constrained, not free.** `COPY_OP_MOVES` lists the legal `(src, dst)` pairs per Op key; section 0 of each Copy tab is a `<select>` built from it, and the pane titles are read-only labels driven by that select. `cpasync.CopyG2SOp` has exactly one entry (GMEM→SMEM) so its picker is `disabled`. `CopyUniversalOp` gets the six cross-space pairs over GMEM/SMEM/RMEM — **TMEM is deliberately excluded**, because it isn't thread-addressable (tcgen05's Ld/St src layout is stride-0 across all 32 lanes), so reaching it requires a tcgen05 Op. `tma_g2s` (the bulk-tensor load) has one entry too, for the same reason as `cpasync`. The four
directional SIMT Ops (`g2r`, `r2g`, `s2r`, `r2s`) likewise have exactly one each — the direction is in
the Op's name and is baked into its MLIR type (`!cute_nvgpu.atom.g2r<...>`), not chosen at
Atom-construction time. `ldmatrix` likewise has exactly one, SMEM→RMEM: the source operand is a `.shared::cta` address and the destination is the register file, both fixed by the instruction encoding — there is no GMEM form (that is cp.async / TMA) and no RMEM→SMEM form (that is `stmatrix`, a different Op). `syncCopyMoves(tabId, p, opKey)` rebuilds the options on every Op change and keeps the current selection when the new Op still permits it; `initCopyPanes(tabId)` runs from `addOuterTab` so the picker and titles are right before the first Render.
- **Collapsible viz**: `attachVizCollapsibles(root)` — injects a ▾/▸ chevron into each `.comp-viz-item` / `.visualization` header in `root`; clicking it folds just that viz's body (viz-box / legend / description). Called once from `addOuterTab` per new panel; the collapsed state lives on the item's class and survives in-place re-renders.
- **Render shortcut**: `TAB_RENDER_FN` (inner-tab name -> render function name), `renderActiveInnerTab`, `attachRenderHints`, `renderShortcutLabel`, `isMacPlatform` — a single document-level keydown listener maps Cmd/Ctrl+Enter to the visible tab's Render
- **Initial render**: `renderAllTabs(tabId, activeTab)` — called from `addOuterTab`, renders every tab once with its shipped defaults so switching to a tab shows a picture instead of an empty box. Relies on the "defaults and presets must render cleanly" rule. The active tab renders LAST so its `updateOuterTabLabel` wins, and each render is try/caught so one bad tab can't blank the rest.
- **Tab framework**: `generateTabContent` (orchestrator — calls each tab's `generateXTabContent`), `addOuterTab`, `switchOuterTab`, `closeOuterTab`, `switchInnerTab` (its `modeIndex` maps tab names to DOM order)
- **Shared helpers**: `showErr`, `showWarn`, `isHighRankLayout`, `collectHighRank`, `updateRankWarning`, `readHighlightTid`, `updateModeBtns`, `updateOuterTabLabel`, `downloadSVG`
- **Input components**: `layoutInputField`, `statusDivs` — ALWAYS use these for layout inputs (see "Layout input convention" below)
- **`infoIcon(text, id)`** — the small `i` that reveals a hint on hover, generating the same
  `.cuo-info-icon` the TV tab's check buttons hand-write, so there is one hint affordance in the app
  rather than two. The bubble is a CSS `content: attr(data-tooltip)`, so the text is **plain text
  only** and is escaped here on the way into the attribute — the MMA focus hint contains a literal
  `W<id>`, which is exactly what would break the tag raw. Pass `id` for a tooltip whose text changes
  at render time and set it with `setAttribute('data-tooltip', ...)`, which needs no escaping of its
  own. Prefer this over a `.hint-inline` paragraph when the text is reference material rather than
  something to read on every visit.
- **Element-type / swizzle helpers**: `DTYPE_BITS`, `dtypeOptions(selected)`, `applySwizzleOffset(x, sw)`, `parseSwizzleSpec(raw)` — shared by the TV, Copy_Atom, make_tiled_copy and TMA tabs. `parseSwizzleSpec` accepts `Sw<B,M,S>`, `Swizzle<B,M,S>` and a bare `B, M, S`; `applySwizzleOffset` swizzles an **element** index, which is NOT the unit CuTe prints a TMA swizzle in — see the TMA section below
- **Layout-string utilities**: `stripTrivialTrailing`, `formatLayoutStr`
- **URL import/export infrastructure**: `FEATURE_SPEC`, `parseKeyParam`, `applyKeyParam` (dispatches on feature name to call the right `renderX`), `exportURL`

### variables.js — named reusable objects

Loaded after the feature scripts, this global controller owns the **Show Variable Table** drawer and versioned localStorage snapshots. Records contain only id, name, inferred type, and clipboard payload. Names and previews use textContent. Stored records are revalidated through the same constructor helpers on restore; storage failures keep the current session usable.

Layout/tensor results normalize to **Layout** with raw layout text, never an encoding URL. Composed storage layouts normalize to **Swizzled Layout**, copying raw `Sw<B,M,S> o shape:stride` text, including identity swizzles; old saved composed Layout records migrate on restore. Compound objects preserve encoding URLs: MMAAtom, CopyAtom (including TMA), TiledMMA, TiledCopy, **TV Layout**, and **Swizzle**. GEMM has return type **None**: its URL can be saved and reopened as an invocation, but its C/D layout is not a returned variable. Its preview explains that gemm writes into D. TV Layout retains its tile and source thread/value constructor when present. Ambiguous multi-output URLs require choosing a result before registration. Layout extraction invokes the existing pure computations and is checked against the committed CuTeDSL oracle.

**Integer** variables are named whole numbers usable in layout syntax. Names are letters and underscores only, so resolution is a token lookup rather than expression evaluation; `INTEGER_VARIABLE_RESERVED` in `cute.js` excludes words the syntax already uses (`o`, `x`, `_`, `None`, `Sw`, `Swizzle`, `ArithTuple`, `Step`). Resolution happens at parse time, not on input: `parseValue` resolves a leaf that is a (possibly negated) name, and `resolveIntegerVariables` substitutes names in whole strings for the parsers that pre-check characters with a regex (`parseExactLayoutInput`, `variablesParseLayout`, `domainOffsetTuple`, `smlTuple`) and in basis scales (`M@1`). An unknown name throws `Unknown variable "…"`. Inputs, exports and session state keep the names; a re-render picks up a changed value. The lookup, `integerVariableValue`, lives in `variables.js`; `cute.js` guards for its absence. Coordinate/index fields (`index`, `local_tile` coord/proj, fragment selections) are not layouts and do not resolve names.

A registered Layout is a snapshot (`variablesRawLayoutChoice` stores resolved text). Object URLs keep names and resolve when previewed, visualized or decoded. Restore and import validate rows inside `variablesWithIntegerScope`, so a row may reference an Integer saved after it. A restored object URL that no longer resolves (its Integer was deleted) is kept rather than failing the whole restore. Import conflicts rename Integers with a trailing underscore so the name stays valid.

Visualize creates a normal app tab and uses `applyKeyParam(tabId, parsed)` without modifying location.search. `setOuterTabName` assigns a persistent custom label, also used by double-click tab renaming. Automatic render labels leave custom names intact. Preview appears under its row button and formats the same constructor/layout results without rendering a second visualization.

The make_tiled_copy_tv TV Layout decoder fills its folded manual controls. Method 2 URLs preserve their original thread/value layouts. For primitive TV maps, candidate compact 2D factorizations are accepted only after checking every thread/value point; unsupported factorizations fail before changing controls. The primitive make_tiled_copy tab remains the general constructor for arbitrary TV maps.

Variable Table sharing uses `CVT1.` plus unpadded base64url of gzip-compressed UTF-8 JSON tuples `[name,type,value]`. Row IDs and UI state are omitted. `variablesEncodeTable` / `variablesDecodeTable` are DOM-free async helpers using native CompressionStream/DecompressionStream; the codec version is independent of localStorage. Both compressed and expanded data are bounded to 4 MiB; decompression reads incrementally and aborts at the bound. Every decoded entry is revalidated through `variablesClipboardChoices`, including type and canonical payload, before any table mutation. Empty tables and Unicode names round-trip. No remote calls or code evaluation occur.

Import merges atomically with current rows: identical name/type/value entries are skipped, conflicting names get bounded numeric suffixes, and IDs are allocated locally. Reimport also recognizes previously suffixed identical entries. Export snapshots current rows before compression, copies the share string with a prompt fallback, and reports its actual character count. Tests cover every variable type, corrupted streams, malformed entries, duplicate names, decompression bounds, failed-import preservation, conflict merges, persistence, and clipboard fallback.

### session.js — persistent open tabs

Loads after feature scripts and `variables.js`. `initializeTabSession()` replaces the
one-default-tab bootstrap, after `initializeVariables()` has restored named objects.
A versioned `cute-layout-visualizer.tabs.v1` localStorage entry records outer-tab
order, custom names, selected inner tabs, raw input/select/textarea values, disclosure
state and an allowlisted subset of constructor/view preferences. It never stores
rendered HTML/SVG, computed Layout instances or clipboard data. Names restore through
textContent; select values must belong to the current supported options.

Restore builds ordinary tabs, seeds constructor preferences, then drives real select
change handlers in DOM order. Parents rebuild dependent options before saved child
values are assigned. Text is reapplied around renders so unfinished/invalid edits
survive. Feature computation remains in existing render functions. IDs are saved as
suffixes and rebound to newly allocated tab IDs, so closing a middle tab does not
corrupt subsequent tabs.

Input/change/click/toggle events debounce writes; lifecycle methods also schedule
saves for programmatic edits and library Visualize actions. Pagehide and backgrounding
flush synchronously, including edits made immediately before a hard refresh. Storage
errors remain nonfatal and use a separate key from the Variables library.

A saved launch key distinguishes reloads from a new shared URL. Reload restores the
current edits instead of reapplying the original URL; explicit navigation opens the
requested visualization alongside the existing workspace. A new browser context is
used by `tests/session.js` to test actual templates/renderers, strict select option
semantics, multiple tabs, renumbered IDs, dirty edits, active scope, names, close,
shared URLs and blocked/corrupt storage.

**Embed mode.** `?key=…&embed=1` is how the user guide shows live examples in an
`<iframe>`. `initializeEmbeddedTab()` opens one tab, applies the key, adds `embed` to
`<html>` and marks the session embedded, so `saveTabSession`/`scheduleTabSessionSave`
are no-ops and the saved workspace is never read. That matters because the guide is
served from the same origin as the app: an ordinary deep link would restore the
reader's tabs into every iframe and save each example into their workspace. CSS under
`html.embed` hides the header, outer and inner tab bars, Variables, presets and hints.
The page posts `{type: 'cute-viz-embed-height', height}` to its parent on load and
on every body resize. In the guide, each example section ends with a
`<div class="viz-embed">` of one or more `<iframe class="viz-embed-frame" data-src=…>`.
`_includes/head_custom.html` (just-the-docs' head hook) folds each group behind a
**Show Interactive Visualization** button, adds one choice button per `data-label`
when a group holds several examples, shows only the chosen frame, and copies
`data-src` to `src` only when a frame is first shown, so a page loads no app copies
until asked. It lays the shown frame out at the app's desktop width (1200px, or the column width if
wider) and scales it to the column with a CSS transform, so an example keeps the app's
own proportions instead of reflowing to the column; the wrapper's height is the
reported height (capped at 2400px) times that scale. `_sass/custom/setup.scss` widens
just-the-docs' content column to 80rem with 1rem gutters. The same include adds a
double-chevron icon button left of the search box in the theme's top bar
(`.main-header`): it toggles `guide-nav-collapsed` on `<html>`, which at 50rem and
wider hides `.side-bar` entirely and centers `.main` in the freed space. The hide is
`!important` because the theme forces the sidebar footer visible with an
`!important` utility class (`d-md-block`). It remembers the choice in `localStorage` (`cute-guide.nav-collapsed`)
and refits the examples. The class is applied while the head loads, so a folded
sidebar does not flash open. `tests/docs_embed.js` runs this script against a minimal DOM. Because the iframe follows
the content height, nothing in embed mode may scale with the viewport: SVG `max-height: 70vh`
caps are replaced by fixed pixels, or the two would grow each other without bound.

### tabs/*.js — one file per tab
Each tab file holds everything specific to that feature:
- `index.js`: BASICS tensor-view indexing; exact sliced layout, base offset, and offset grid.
- The HTML template generator `generateXTabContent(id)`
- The mutable state object (e.g. `layoutState`, `tvState`, `compState`, `cplState`, `ldState`)
- The main `renderX(tabId)` function
- Per-grid helpers if any (e.g. `renderCompGrid`, `renderCplGrid`)
- Mode/toggle helpers (e.g. `setLayoutMode`, `toggleComplement`)
- Preset helper `setX` and export helper `exportX`

### style.css
All styling. Key sections: outer tab bar, inner tabs, controls panel, viz-box, composition 2x2 grid, mode-btn-group, error/warning message boxes.

Two control styles sit beside `.mode-btn` and exist for the same reason — a `.mode-btn` is right for
a picker inside a viz header, and too quiet for a switch that changes every cell in the tab:
`.view-toggle` is the full-width amber toggle (the MMA tabs' **Alternative View**), and
`.seg-control` frames a `.mode-btn` pair so it reads as one control rather than two stray buttons
(**Show TVs / Show Warps**). Both are declared **after** `.mode-btn-group` on purpose: a
`.seg-control` element must not also carry `.mode-btn-group`, or the two single-class rules tie on
specificity and source order decides `gap`.

`.seg-control.seg-stacked` turns the frame into a full-width **column**. A two-way switch fits the
controls panel as a row; three options named `partition_A` / `partition_B` / `partition_C` do not,
and shrinking them to `A / B / C` would drop the word the control is actually naming. `partition_abc`
uses it; `partition_sd`'s two-way S/D switch does not need it.

## Display modes

Every layout-type visualization must expose the BASICS Layout controls: combinable value/index/coord modes and a separate Zoom in / Zoom out button outside the mode group. Fullscreen does not replace zoom. The zoom button uses `${hostId}-zoom`, calls shared `toggleZoom(hostId)`, and rendering calls `applyZoomState(hostId)` to retain zoom across label, stage, and input changes. This includes the layouts returned by the UTILITY helpers.

Each SVG grid supports 3 cell-label modes via the value/index/coord button group:
- **value**: `layout(i)` — the mapped output value
- **index**: flat 1-D coordinate (`m + n*M`, column-major)
- **coord**: `(m, n)` — the 2D grid coordinates

## Shareable URLs (export / import)

`encodeKeyParam` is the pure query encoder used by Export URL. Embedded constructor URLs use `encodeNestedKeyParam`, which also escapes hyphens so they cannot become outer field separators. `tests/decoding.js` exercises these production encoders and the consuming pure decoders/computations together, including pointwise agreement with existing oracle results. Its browser API guards ensure this suite cannot silently become a render or clipboard test.

The URL accepts `?key=<feature>[-<method>]-<input1>[-<input2>]` to deep-link into a visualization. Examples:
```
?key=layout-(10,10):(1,10)
?key=composition-(4,4):(4,1)-(2,2):(1,2)
?key=tv-1-(32,4):(1,32)-(8,16)
?key=tv-2-(2,3):(3,1)-(2,2):(2,1)
?key=complement-(2,2):(1,2)-(4,4):(1,4)
?key=logical_divide-(12,32):(32,1)-3:1\n8:1
?key=local_tile-(16, 16):(16, 1)-(4, 4)-(1, 2)
?key=local_tile-(32, 64):(64, 1)-(8, 16, 4)-(1, 2, _)-(1, X, 1)   # proj is the optional 4th
?key=zipped_product-(2,2):(1,2)-(2,2):(1,2)
?key=blocked_product-(2,2):(1,2)-(3,3):(1,3)
?key=raked_product-(2,2):(1,2)-(3,3):(1,3)
?key=make_copy_atom-universal-128-half_t
?key=make_copy_atom-ldmatrix-128-half_t-4-1   # ldmatrix adds num_matrices, transpose
?key=make_copy_atom-ldmatrix16x16x8b-128-int8_t-2-1   # unpack_bits is fixed to None
?key=make_tiled_copy-cpasync-128-half_t-((8,16),8):((128,1),16)-(16, 64)
?key=make_tiled_copy_tv-cpasync-128-half_t-(16,8):(8,1)-(1,8):(1,1)
?key=swizzle-(8, 8):(8, 1)-3, 0, 3
?key=make_mma_atom-f16bf16-half_t-float-16   # op, ab_dtype, acc_dtype, K
?key=make_mma_atom-tf32-na-na-8             # 'na' where the Op takes no dtype
?key=make_tiled_mma-f16bf16-half_t-float-16-(2, 2, 1)-(32, 32, 16)
?key=make_tiled_copy_ab-A-f16bf16-half_t-float-16-(2,2,1)-(32,32,16)-ldmatrix-4-0-16-tv-0
?key=make_tiled_mma-tf32-na-na-8-(2, 2, 1)-na   # 'na' is also "no permutation_mnk"
?key=make_tiled_tma_atom-half_t-(256, 128):(128, 1)-3,4,3-(64, 64):(64, 1)-(64, 64)
?key=tma_partition-1024-float-3,4,3-(8, 32):(32, 1)-(4, 2)
?key=partition_sd-S-universal-32-half_t-((8,4),(2,2)):((16,2),(8,1))-(8, 16)-5-(16, 32):(1, 16)
?key=partition_abc-A-f16bf16-half_t-float-16-(2, 2, 1)-na-5-(64, 48):(48, 1)   # 'na' = no permutation_mnk
```
- Parsing is in `parseKeyParam()` (driven by `FEATURE_SPEC` in ui.js).
- A feature may declare `optional: N` alongside `inputs`, accepting `inputs .. inputs+N` values. That
  is how `make_copy_atom` grew `num_matrices` / `transpose` for ldmatrix without
  invalidating shorter links. `exportMCA` emits 3 inputs for SIMT Ops and 5 for
  LdMatrix Ops. The legacy sixth `unpack_bits` input is accepted but ignored;
  imports normalize it to `None`, and new exports omit it.
- **A `<select>` whose options are rebuilt per Op must be repopulated BEFORE the value is assigned.**
  `sel.value = '2'` on a select still holding the previous Op's options is a silent no-op, and the
  render then runs with a stale parameter. `setMCA` and `applyKeyParam` both call `mcaRenderOpParams`
  first for exactly this reason.
- Rendering is in `applyKeyParam()` (dispatches to the tab's render function).
- Export buttons live next to each Render button and call `exportURL(btnId, feature, ...inputs)`.

## Testing

**This repo is a PORT, so the tests are differential and CuTeDSL is the oracle.**
`layout.js` ports pycute / `include/cute/layout.hpp`; the Copy tabs port
`cutlass.cute`'s copy constructors. A port is correct exactly when it agrees with the
thing it was ported from — so nothing here is checked against a hand-written expectation
when a `cutlass.cute` call can produce it instead.

```
npm test                      # node only; reference.json is committed
node tests/run.js tma         # only sections matching a filter
node tests/run.js --timings   # per-section and total elapsed time
npm run reference             # regenerate reference.json (needs nvidia-cutlass-dsl)
npm run reference:check       # fail if it drifted
```

Layout:

```
tests/cases.json        the shared corpus — inputs as CuTe layout STRINGS, so the
                        parser is exercised on the way in
                        Sections: layout_ops, basis_ops, make_layout_tv, make_tiled_copy,
                        copy_atom, ldmatrix_atom, mma_atom, tiled_mma, tma_atom,
                        tma_partition, partition_sd, partition_abc, swizzle, local_tile
tests/gen_reference.py  runs cases.json through CuTeDSL -> tests/reference.json
tests/reference.json    committed golden output (never hand-edit)
tests/harness.js        loads the browser globals into node
tests/run.js            runs cases.json through the JS port and diffs
tests/unit.js           only the parts with no CuTeDSL analogue
tests/dom_smoke.js      the tabs' RENDER paths against a DOM shim — every preset,
                        renderAllTabs, and every ?key= round-trip. Part of `npm test`.
tests/gpu_check.py      OPTIONAL, needs a GPU. Compiles and EXECUTES each Op a
                        tab offers -- the gate for adding one. Not in `npm test`.
```

For every layout-valued result the suite compares the printed layout, its `size`/
`cosize`, **and its value at every point of the domain**. The pointwise check is the one
that matters: two different strings can describe the same map, but a divergent value is
always a real bug.

The math and DOM harnesses use `createBrowserContext` from `tests/harness.js`.
It keeps browser globals isolated in a VM realm, using `DONT_CONTEXTIFY` when
Node supports it. Ordinary VM globals avoid costly proxy lookups in recursive
layout functions; older Node versions retain the contextified fallback.

WGMMA retains every constructor case and its layout metadata checks. Pointwise
checks are deduplicated only for an identical actual shape/stride paired with the
same interned oracle record. Every distinct map is still evaluated without
sampling, and a changed trait receives a new pointwise check.

No GPU is needed to regenerate. Every layout in the corpus is static, so the generator
runs entirely at **trace time** inside one `@cute.jit` function. It tolerates the MLIR
compilation of that combined trace failing (tracing a hundred unrelated TMA descriptors
in one function does that) but only after verifying every case was evaluated first.

### The math is not the tab

`run.js` diffs the math against CuTeDSL. It cannot see the other half of a tab: a mistyped element id,
a preset that throws, a `<select>` whose options are rebuilt after its value is assigned, a pane that
never receives an SVG. Those stay invisible until someone opens the page — and for `applyKeyParam`,
until someone opens a shared **link**, which is worse because it throws during init outside any
try/catch.

`tests/dom_smoke.js` runs the real render functions against a DOM shim rich enough to execute them,
and fails on a throw, a populated error box, an element id no template declared, or an empty
visualization pane. It drives `initCopyPanes` + `renderAllTabs` (exactly what `addOuterTab` does),
every preset button found in the generated markup, and every `?key=` form through `parseKeyParam`.
It is Node-only and part of `npm test`.

It has already earned its place twice: it caught `make_mma_atom`'s K `<select>` reading `''` on the
first render (the options are built by `mmaSyncControls`, and the code was leaning on the browser
auto-selecting option 0 after an `innerHTML` swap), and it caught `updateCopyPaneTitles` blind-probing
for an atom pane pair that only two of the four Copy tabs have.

Two things it needs and a new tab must not break: controls are seeded from the markup's declared
defaults (`value="…"`, `<textarea>` bodies, `<option selected>`), and every preset button's handler
must be `setX('${id}', ...)` so the driver can find it.

**Handler arguments are obtained by EVALUATING the handler with its target stubbed, never by regex.**
The markup is two decodings away from the values a browser passes: character references resolve
first, then the JS parser resolves backslash escapes. A regex gets both layers wrong — it hands back
`&lt;` where the browser hands back `<`, and the two characters `\n` where the browser hands back a
newline. `handlerArgs` runs the onclick through `vm.runInContext` instead, which is what the browser
does, so both layers are right for free.

**Silence is the failure mode to design against here.** Two `local_tile` presets were dead for four
commits — a `\n` in the template literal put a real newline inside the onclick's single-quoted
string, so the browser raised a SyntaxError and the button did nothing — and dom_smoke did not
notice, because its matcher's `.` does not cross a newline and it *skipped* what it could not parse.
Two checks close that off, and neither should be removed: **every inline handler must parse as JS**
(405 of them, covering handlers the driver never invokes), and **every preset button must be
accounted for** as having actually run, rather than merely the ones a pattern liked.

### Only ship an Op a user can actually use

Three things can be true of a DSL Op, and only the third earns it a place in a tab:

1. it **constructs** — the dataclass accepts your parameters
2. it **traces** — `make_*_atom` returns layouts
3. it **lowers and runs** — MLIR → NVVM → PTX, and the numbers come out right

`cases.json` + `gen_reference.py` can only ever reach (2): the reference generator runs
entirely at trace time and explicitly *tolerates* MLIR compilation failing. So a tab can
be fully green and still be advertising an instruction nobody can execute.

`tests/gpu_check.py` closes that gap and is the gate for adding an Op. It is optional and
NOT part of `npm test` — the standard suite stays GPU-free on purpose — but run it before
adding an entry, and re-run it after a CuTeDSL upgrade. Verified on a GB200 (sm_100): all
ten `make_mma_atom` configurations compile and compute correctly.

**Do not trust the DSL's own support matrix.** `cute/nvgpu/warp/mma.py:47-77` carries a
commented table with a `DSL` column marking each instruction Y/N. It is **stale**: TF32 is
marked `N` with no DSL class, yet `MmaTF32Op` exists, traces, lowers and computes correctly
(rel err 6.8e-4 on a GB200 — exactly tf32's 10-bit mantissa, which is itself the proof the
hardware really did tf32 math rather than silently widening to fp32). Trust the hardware
over the docstring. The table is still useful as a *map of what does not exist yet* — F64
`m8n8k4` and `m16n8k{4,8,16}`, all the integer types (I8/U8/I4/U4/B1), TF32 sparse — none
of which have a DSL class at all, so none can be offered.

It also marks `MmaF16BF16SparseOp` as `[I]` = internal release only, which is a second,
independent reason it is excluded beyond the drawability argument below.

### When you add a tab, you add tests — this is not optional

A tab that ports a CuTe operation and has no case in `tests/cases.json` is
undifferentiated from a tab that gets it wrong. The checklist:

1. **Find the `cutlass.cute` entry point** your tab models. Almost everything is
   reachable at trace time with no GPU — `cute.composition`, `cute.make_layout_tv`,
   `cute.make_tiled_copy`, `cpasync.make_tiled_tma_atom`, `cpasync.tma_partition` all
   work from plain `@cute.jit`.
2. **Extract the DOM-free computation** out of `renderX` if it is not already separable.
   The render function reads the DOM and writes HTML; the math in the middle should be a
   pure function taking parsed inputs and returning the results. `tmaComputeAtom` and
   `tpComputePartition` are the pattern — `tpComputePartition` was carved out of
   `renderTmaPartition` for exactly this reason.
3. **Add cases to `tests/cases.json`** — its own section if the tab needs one, with a
   `_comment_<section>` saying what the oracle is and why.
4. **Add the section to `SECTIONS` in `tests/gen_reference.py`** and a matching block in
   `tests/run.js`.
5. **Run `npm run reference` and commit `reference.json` alongside the code.**
6. **Only what CuTeDSL cannot express goes in `tests/unit.js`** — the string parsers, and
   the validation CuTe skips (see below). Everything else belongs in `cases.json`, because
   a case with an oracle stays true when CUTLASS changes and a hand-written expectation
   does not.

Also add the tab's presets as cases where they are cheap: a preset that renders is not
the same as a preset that renders the *right* thing.

### What CuTeDSL cannot be the oracle for

Two categories, both in `tests/unit.js`:

- **Input handling.** CuTe's inputs are C++ types; this tool's are text. `parseLayout`,
  `mtcParseTiler`, `parseSwizzleSpec`, `tmaParseSmemField`, and `tmaSwizzleInfo`'s
  byte→element conversion have nothing to diff against.
- **Validation CuTe skips.** `mtcCoverageCheck`, `mtcVectorizationCheck`,
  `mtcRequireCompact`, the TMA host-`assert()` issues, and `tpComputePartition`'s
  permutation / divisibility guards all exist *because* CuTe compiles and runs those
  configurations while being silently wrong (see "Validation that CuTe itself skips").
  By construction the DSL cannot be the oracle; the expectations encode the C++
  preconditions instead. `mcaLdmatrixAtom`'s two refusals belong here for the same
  reason: `num_matrices ∉ {1,2,4}` the DSL *does* reject, but a `.trans` on a
  non-16-bit element and an element wider than 64 bits it accepts and silently
  recasts.

One thing `run.js` does check against the DSL here: for every `tma_atom` case CuTeDSL
accepted, the tab must report **no** error-level issue. A validation that fires on valid
input is as broken as one that misses invalid input.

`mma_atom` is EXHAUSTIVE over its parameter domains (16 cases) for a reason beyond
coverage: it is what pins the tab's load-bearing claim that the three layouts depend
only on `(op family, K)`. `run.js` groups the cases by that key and requires every
member of a group to produce identical layout strings, so if a future CUTLASS made
`acc_dtype` matter, the suite would say so rather than the tab quietly lying. It also
checks each operand is a bijection onto the tile the tab draws it over — `size` and
`cosize` both equal `M*K` / `N*K` / `M*N` — since a grid of the wrong shape is exactly
the failure a layout string alone would not reveal.

`ldmatrix_atom` does the same trick for the facts the tab draws but the DSL does not name:
the tile the panes are placed into must equal `cosize` on **both** sides (a tile bigger or
smaller would draw empty cells or silently wrap); `size/cosize` on the src side must equal
`32/liveLanes`, i.e. the greyed-out lanes are exactly the broadcast factor; and
`liveLanes === tile rows`, which is the `matrixBytes/16` identity above. All checked against
CuTeDSL's own `size` and `cosize` rather than against a guess. The section also pins each
Op's parameter domains, since a tab offering an out-of-domain `num_matrices` would produce
nothing but error boxes.

The `unpack_bits` cases exist for a claim the tab makes in prose: that the parameter selects
the `LdsmSzPattern` and changes no layout. Those cases pass the argument to CuTeDSL and diff
the result against a derivation that never received it, so the claim is enforced rather than
asserted.

### The harness, and the load-order hazard

`tests/harness.js` concatenates every source file into one script and copies the
top-level `const`/`let`/`class` names onto `globalThis` — those never reach the global
object the way function declarations do, so they cannot be read out of a per-file vm
context. It also **fails loudly on a duplicate top-level lexical name across files**,
which in the browser would silently shadow. That is the same hazard the dependency-graph
warning above describes, now enforced rather than remembered.

## Conventions for adding a NEW tab

Every new tab MUST:

1. **Live in its own file** under `tabs/yourtab.js`.
2. **Define `generateYourTabContent(id)`** that returns the HTML template (uses `${id}` interpolation). Start with `<div id="${id}-tab-yourtab" class="panel">...</div>`.
3. **Use `layoutInputField(...)` and `statusDivs(prefix)`** from ui.js for ALL layout inputs (never hand-roll `<input>` blocks for layout strings).
3b. **Give every `.viz-box` an inner `div[id]`** to hold the SVG — `<div class="viz-box"><div id="${id}-x-svg"></div></div>`. Putting the id on the `.viz-box` itself silently costs you the fullscreen button; see "A `.viz-box` MUST wrap its SVG host" above.
4. **Call `updateRankWarning(warnId, [[label, val], ...])`** in the render function for every layout input, so the rank-warning appears if the user enters a rank > 2 layout.
5. **Support URL import/export**:
   - Add an entry to `FEATURE_SPEC` in ui.js: `{ yourtab: { inputs: N } }` (or include `methods: [...]` if multiple input methods).
   - Add a `case 'yourtab':` branch to `applyKeyParam` that populates the inputs and calls your `renderX`.
   - Add an "Export URL" button in the tab HTML that calls your `exportX(tabId)`, which wraps `exportURL(btnId, 'yourtab', ...inputs)`.
6. **Add preset buttons** in the tab HTML that call a `setX(tabId, ...)` helper (which sets the inputs and calls `renderX`).

Then wire it into the shell:

7. **Register the tab button** in `generateTabContent` in ui.js with a `data-scope` — e.g. `<div class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'yourtab')">Your Tab</div>`. Pick the scope the tab belongs to (see "Scopes" below).
8. **Add to `modeIndex`** in `switchInnerTab` in ui.js: `{ ..., yourtab: <next index> }`. The index must match the tab's order inside `.tab-bar`.
8b. **Add to `TAB_RENDER_FN`** in ui.js: `{ ..., yourtab: 'renderYourTab' }`, and give the tab's `<div class="tab">` a `data-tab="yourtab"` attribute. This is what Cmd/Ctrl+Enter uses to find the render function of whichever tab is visible. Name the tab's main button exactly `Render` — `attachRenderHints` keys off that text to inject the keyboard hint, and skips variants like "Render Inverse" that are toggles rather than the tab's main render.
9. **Call your generator** from `generateTabContent`: append `${generateYourTabContent(id)}`.
10. **Load the script** in `index.html`: `<script src="tabs/yourtab.js"></script>` (must appear after ui.js, before the inline init).
11. **Document it in this file** under "What lives where → tabs/*.js".
12. **Add differential tests** — see "Testing" above. A new tab without cases in
    `tests/cases.json` is not finished.

## Scopes (tab groups)

The tab bar is grouped into **scopes** so it doesn't become a wall of buttons. Each scope is a named bucket; only one scope's tabs are visible at a time. Current scopes:

- `utility` — Hopper `make_smem_layout_a`, `make_smem_layout_b`, and `make_smem_layout_epi`. Accent color: cyan (`#06b6d4`).
- `basics` — Layout, TV Layout, Swizzle, Index. Accent color: blue (`#3b82f6`).
- `operations` — the CuTe layout-algebra tabs (composition, complement, divide/product variants, `local_tile`, and `domain_offset`). Accent color: purple (`#a855f7`).

  **`local_tile` uses CuTe's tiler convention, not the Divide tabs'.** A single line without a top-level
  colon is a *Shape* tiler — `(8, 32)` means one tiler mode per tensor mode, exactly as
  `local_tile(data, Shape<_32,_64>{}, coord)` does. Reading it as a single layout tiler (what the
  Zipped / Divide tabs do) collapses the "rest" mode to rank 1 and makes a 2-D coord impossible; that
  bug ate every preset on the first pass. A line *with* a colon is still a single layout tiler, and
  several lines are still one per mode. It also uses `parseValue`, not `parseLayout`, because the
  latter pads a bare `8` out to `(8,1)` and would silently invent a second tiler mode.

  **`proj` is pure pre-processing, and the tab implements it as exactly that.**
  `local_tile(t, tiler, coord, proj)` is *defined* as
  `local_tile(t, dice(proj, tiler), dice(proj, coord))` (tensor_impl.hpp:1049), so `ltDiceTiler`
  runs before anything else and everything downstream — `zipped_divide`, the slice, both grids,
  the rank warning — sees only the projected tiler. It is what lets one
  `cta_tiler = (BLK_M, BLK_N, BLK_K)` and one `cta_coord = (m, n, _)` tile all three GEMM operands.
  `proj` and `coord` decide independent things per dimension: `proj` decides whether the tiler mode
  exists at all (a number **selects** it, `x` / `_` / `None` **masks it out**), and `coord` matters
  only for the survivors, where an index picks a tile and `_` keeps the mode as the result's k-loop
  mode. A masked dimension's coord component is thrown away **unread** — that is the point, since
  `cta_coord`'s `m` and `n` are concrete and gA must discard `n` while gB discards `m`. Verified
  against CuTeDSL: `(1, 2, _)`, `(1, 999, _)` and `(1, _, _)` under `(1, x, 1)` all give the same
  layout and origin.
  The rank warning deliberately reports the **projected** tiler: a rank-3 tiler is the normal case
  with a proj, so warning about the pre-dice form would be noise.

  **Both fields normalize on Render** (`projNorm` / `coordNorm`, computed in `ltComputeLocalTile` so
  the strings are unit-testable, written back by `renderLocalTile`). Every selected dimension comes
  back `1` and every masked one `_`, because `dice` never reads the value — `(2, X, 7)` and
  `(1, _, 1)` are the *same* projection and one spelling stops that looking like a distinction the
  tool tracks. The coord is rewritten **in the masked slots only**: a number there is discarded
  unread, so leaving it on screen would imply it still selects something; surviving slots keep
  exactly what was typed. Without a proj nothing is masked and neither field is touched — in
  particular a blank coord stays blank rather than expanding to `(_, _)`. Normalization runs only on
  **success**, so a rejected input stays on screen to be fixed, and only from the Render path —
  neither field has an `oninput` handler, so it cannot fight typing. `dom_smoke` asserts the
  write-back lands in the right box, which the pure test cannot see.

  **The field takes VALUES, and CUTLASS C++'s `Step<_1, X, _1>` is deliberately refused.** `_1` is
  `Int<1>` — a template parameter, not something anyone types into a text box — so the grammar is
  `(1, x, 1)` or the DSL's `(1, None, 1)`. `ltParseProj` still *recognizes* both C++ spellings well
  enough to name them in the error, because `Step<_1, X, _1>` is exactly what gets pasted out of a
  GEMM kernel and "Cannot read proj component" would be a poor answer to it. `parse_lt_coord` in
  `tests/gen_reference.py` is the Python twin of this grammar and must stay in step; the refusals are
  pinned in `tests/unit.js`, since CuTeDSL takes C++ types and cannot be the oracle for text.

  **A rest mode can itself be a tuple**, which a single layout tiler routinely produces
  (`(2,(2,16))`). A scalar coord component into such a mode is a *flat* index into it — CuTe's
  `crd2idx` does `idx2crd` on it first — so the "which tiles survived" scan decomposes the rest
  index col-major keeping each mode flat, rather than comparing against `idx2crd`'s nested
  coordinate. Comparing structurally selected **zero** tiles and left `kept[0]` undefined.
  CuTeDSL is not the oracle for this one: its MLIR `crd2idx` cannot infer a result type for that
  coord/layout pair at all, so the case lives in `tests/unit.js`.
- `copy` — the copy-construction pipeline: `make_copy_atom` (one instruction), then `make_tiled_copy` / `make_tiled_copy_tv` (replicate it over a tile), `make_tiled_copy_A/B` (match a copy to an MMA operand), then `partition_sd` (hand that TiledCopy a tensor and one thread), plus `make_tiled_tma_atom` and `tma_partition` (the TMA path, which bypasses threads entirely). Accent color: emerald (`#10b981`).
- `mma` — the MMA side: `make_mma_atom`, then `make_tiled_mma`, then `partition_abc` (hand that TiledMMA a tensor and one thread), `partition_shape_abc` (the same partition's shape from a tile shape alone), then `make_fragment_abc` (the register layout produced from that partition). Accent color: amber (`#f59e0b`). The natural next tab is `make_tiled_copy_A/B/C`, which is where the copy and MMA scopes finally meet — a TiledMMA's `tv_layout_A` is literally the `layout_tv` they hand a copy.

### How scopes are wired

- **Markup**: `generateTabContent` emits a `<div class="tab-nav" data-scope="...">` wrapping the scope selector (`.tab-scope-bar` with `.tab-scope-btn` pills) and the tab bar (`.tab-bar` with one `<div class="tab" data-scope="...">` per tab). The `data-scope` attribute on each tab assigns it to a group.
- **CSS**: `.tab-bar[data-scope="X"] .tab[data-scope="Y"] { display: none; }` hides tabs that don't belong to the current scope. Accent colors also key off `data-scope` — e.g. `.tab[data-scope="operations"].active` is purple.
- **JS**: `switchTabGroup(tabId, scope)` flips the attribute on `.tab-nav` + `.tab-bar`, toggles the `.active` class on the scope buttons, and auto-activates the first tab in the new scope if the previously-active tab is now hidden. `switchInnerTab` also syncs the scope attribute + scope-button active state so URL deep-links (and programmatic tab switches) keep the selector in sync with the visible tab.

### Adding a new scope (e.g. `mma`, `copy`)

1. **Add a scope button** to `.tab-scope-bar` in `generateTabContent` with a unique `data-scope` value and a count of tabs it will hold:
   ```html
   <div class="tab-scope-btn" data-scope="mma" onclick="switchTabGroup('${id}', 'mma')">
     <span class="tab-scope-icon">⬡</span>MMA
     <span class="tab-scope-count">N</span>
   </div>
   ```
2. **Tag every new tab** with your scope — `data-scope="mma"` on the `.tab` div.
3. **Add accent-color CSS** in `style.css` for the new scope:
   - Left-stripe color: `.tab-nav[data-scope="mma"]::before { background: <color>; }`
   - Active scope-button: `.tab-scope-btn[data-scope="mma"].active { ... }`
   - Active tab within that scope: `.tab[data-scope="mma"].active { ... }`
   - Optional: active-count badge tint inside the active scope button.
4. **Filter CSS** — add one line in `style.css` for the new scope:
   ```css
   .tab-bar[data-scope="mma"] .tab:not([data-scope="mma"]) { display: none; }
   ```
   This hides any tab that doesn't belong to `mma` while the `mma` scope is active. No other CSS edits needed.

Adding a tab to an existing scope is just step 2 with the existing scope name — no CSS changes needed.

## Where copy-related concerns live

The copy pipeline is deliberately split across three tabs, one concern each. Keep it that way when
adding new copy atoms.

| Concern | Tab | Scope | Why there |
|---|---|---|---|
| What one instruction moves | `make_copy_atom` | `copy` | A property of the Op + dtype alone |
| How the atom is replicated over a tile, given (layout_tv, Tiler_MN) | `make_tiled_copy` | `copy` | The primitive `_make_tiled_copy` takes exactly these two |
| Deriving (layout_tv, Tiler_MN) from a thr/val pair | `make_tiled_copy_tv` | `copy` | One of several ways to compute the primitive's arguments |
| What one TMA instruction moves, and the descriptor behind it | `make_tiled_tma_atom` | `copy` | A property of (tensor, smem layout, tiler) — no threads involved |
| How a tile is split into instruction-sized chunks | `tma_partition` | `copy` | Needs only the atom's element count and the SMEM order |
| Regrouping existing register storage for a copy | `retile` | `copy` | Returns a new view of the same scalar slots; no allocation or transfer |
| Matching copy instruction ownership to a TiledMMA operand | `make_tiled_copy_ab` | `copy` | Uses the MMA operand TV layout as the copy target; no tensor partitioning |
| What ONE THREAD of a TiledCopy gets, over a whole tensor | `partition_sd` | `copy` | The only thing a `ThrCopy` does; needs a tensor, which no other copy tab takes |
| Whether the access pattern is coalesced / bank-conflict-free | `tv` | `basics` | A property of (TV layout, **data layout**) — no atom involved |

### The six SIMT Ops produce one identical Atom

`CopyUniversalOp`, `cpasync.CopyG2SOp` and the four directional Ops (`CopyG2ROp`, `CopyR2GOp`,
`CopyS2ROp`, `CopyR2SOp`) all give `ThrID = 1:0` and `ValLayoutSrc == ValLayoutDst == (1, N):(0, 1)`.
They share `kind: 'simt'` and the same render path, on purpose — the picture is of the data movement,
and these Ops move data identically.

**What the directional Ops add is memory attributes, and those change no cell.** They are
`make_copy_atom` kwargs, not Op fields: `memory_order`, `memory_scope`, `l1c_evict_priority`,
`shared_space` on all of them, plus `l2_prefetch_size` / `load_cache_mode` / `invariant` on the load
side and `store_cache_mode` on the store side. (Those asymmetries are the tell that this is not one
parameter set gated by direction — prefetch and `ld.global.nc` have no store analogue, and SMEM has no
L1/L2 policy, so the two shared-memory Ops get only the sync knobs.) Measured across all 32 settings of
`CopyG2ROp`'s: **1** distinct `(ThrID, src, dst)` triple, **26** distinct MLIR atom types. So
`MCA_OPS[key].attrs` NAMES them in the params box rather than rendering controls — a control that
cannot change a cell is noise, the same call as `unpack_bits` not being a parameter of
`mcaLdmatrixAtom`.

Two things the attributes *do* change, worth not forgetting: the emitted PTX, and the fact that
`CopyG2RTrait` / `CopyR2GTrait` override `unpack()` to accept a **runtime** `cache_policy` (an `Int64`
from `createpolicy`) which `CopyUniversalTrait` cannot.

**Three cross-parameter rules the DSL enforces**, found by writing the `attrs` test cases and watching
them fail — worth knowing before adding more:

- `invariant` requires every other memory feature at its default
- `load_cache_mode` must be `ALWAYS` unless `memory_order` is `WEAK`
- `store_cache_mode` must be `WRITE_BACK` unless `memory_order` is `WEAK`

A one-attribute-at-a-time sweep never hits these; they only bite on combinations.

`CopyS2ROp` shares SMEM→RMEM with the whole ldmatrix family but is the single-thread load, so its
layouts are completely different — same `COPY_OP_MOVES` entry, opposite ends of the tab.

`make_copy_atom` keeps the DSL's two-step split visible: an Op is constructed with its own fields
first, then `make_copy_atom(op, dtype, num_bits_per_copy)` turns it into an Atom. `MCA_OPS[key]`
carries `params` (the constructor params) and `kind` (which derivation and which viz). The two SIMT
Ops have no params, which is why section 1 states that instead of rendering controls;
`warp.LdMatrix8x8x16bOp` has two and they appear there. `tcgen05.Ld*` (repeat, pack) slots into the
same area.

All four Copy tabs render into `-<prefix>-src-svg` / `-<prefix>-dst-svg` rather than a single host.
For `CopyUniversalOp` and `cpasync.CopyG2SOp` the two panes are identical, because
`ValLayoutSrc == ValLayoutDst`; they diverge for shuffling atoms such as `ldmatrix`, where the
src layout is an *addressing* pattern (which lane points where) and the dst layout is the register
outcome. Keep the two render paths separate even while they agree.

### make_copy_atom's LdMatrix family

Three Ops, all warp-collective SMEM→RMEM loads with `ThrID = 32:1` and a genuinely divergent
src/dst pair. `MCA_LDSM_SPECS[key]` carries the geometry and the parameter domains;
`mcaLdmatrixAtom(opKey, elemBits, numMatrices, transpose)` is the one DOM-free derivation for all
three. `MCA_OPS` entries just name a spec via `ldsm`.

| Op | matrix | unitBits | bytes/matrix | num_matrices | transpose | unpack_bits |
|---|---|---|---|---|---|---|
| `LdMatrix8x8x16bOp` | 8x8 | 16 | 128 | 1, 2, 4 | optional | **rejected** |
| `LdMatrix16x8x8bOp` | 16x8 | 8 | 128 | 2, 4 | **required** | None, 4, 6 |
| `LdMatrix16x16x8bOp` | 16x16 | 8 | 256 | 1, 2 | **required** | None, 4, 6 |

The domains are enforced by `__post_init__`, so `mcaSyncLdsmControls` rebuilds the `num_matrices`
options per Op and pins-and-disables `transpose` where it is mandatory.
`unpack_bits` is fixed to `None` for every Op; no selector or packed-source preset is exposed.

**`matrixBytes/16` is the load-bearing constant.** A lane addresses 16 B, so it is simultaneously the
rows per matrix and the lanes one matrix consumes, which is why `liveLanes === tile rows` always
(asserted in the tests). 8x8 of 16-bit and 16x8 of 8-bit are both 128 B and therefore both give
`8*k` rows; 16x16 of 8-bit is 256 B and gives `16*k`.

**`LdMatrix16x8x8bOp` is the one that is NOT a re-parameterization.** It has no direct PTX form: the
DSL lowers it to `.m16n16` plus address and value permutations chosen to match
`stmatrix.m16n8.trans`. That permutation is baked into `ValLayoutSrc`, which is a **rank-4 thread
mode** `((2,2,4,2), R):((R, 8R, 2R, 0 or 16R), 1)` rather than the `(live, broadcast)` pair every
other Op has. Concretely the lane→row map is permuted — `T0→r0 T1→r1 T2→r8 T3→r9 T4→r2 T5→r3
T6→r10 …` — which the src pane now shows directly, and which is exactly why this Op earns a
visualization rather than a table row.

**`unpack_bits` changes NO layout.** It selects the `LdsmSzPattern` the DSL hands to MLIR (`u8` /
`u4x16p64to8` / `u6x16p32to8`), i.e. the PTX qualifier and the packed source container — 16x4b with
64b padding, or 16x6b with 32b padding, widened into 8-bit registers. Verified identical across all
**156** accepted combinations of the two 8-bit Ops, which is why it is not a parameter of
`mcaLdmatrixAtom` at all; the render path stores `null` (CuTeDSL `None`) and explains why
unpacking has no selector. A selector cannot change any drawn cell, and packed-source
interpretation is outside this tab. The differential
`unpack_bits` cases in `tests/cases.json` retain evidence for the unchanged-layout claim.

**`num_matrices` decides how many lanes' addresses the hardware CONSUMES, not how much a lane
addresses.** A lane always covers one 128-bit row; it consumes `(matrixBytes/16) * num_matrices` of
the 32 lanes.
The lanes it does not consume still execute the instruction and still hand over an address operand —
`.sync.aligned` requires the whole warp converged, and there is no membermask on this instruction —
so `ValLayoutSrc` has to be a total function over the warp. CuTe writes that as a **stride-0** second
thread mode, aliasing the ignored lanes onto live ones: in-bounds, branchless, and it makes
`size` exceed `cosize` by exactly the broadcast factor. Those lanes are the ones drawn in
`TV_DISABLED_FG`.

**Src and dst are not paired by `(t, v)`.** At `.x1` a lane has 8 source slots against 2 destination
slots, so there is no slot-to-slot correspondence to draw; the two layouts relate only through the
codomain, covering the same cells and nothing more. Do not add a connector between the panes. Src is
*which lane points at which 16 B row*; dst is *which lane ends up holding which element*; the data
crosses lanes inside the instruction, so a lane never receives the row it addressed.

**Everything the derivation returns is the instruction's fixed geometry divided through by the
element width** — which is what `copy_internal_type` does in the DSL, and why `Float32` gives an 8x4
tile where `Float16` gives 8x8 for the same instruction. The scale is `unitBits / elemBits`, so the
same three structural branches appear for every Op, just around a different unit:

- element **is** the transpose unit — the base case (`half_t` for the b16 Op, `int8_t` for the 8b ones)
- element **smaller** — a leading value mode of `unitBits/e` appears, because the transpose moves
  whole units so the elements packed inside one stay adjacent
- element **larger** — an element spans several units, which the transpose separates, so the
  transposed thread mode drops **below 32 lanes**

The tab reports that last case rather than hiding it: CuTeDSL recasts happily and returns a layout,
but the transpose is `unitBits` wide whatever `copy_internal_type` says. Elements wider than 64 bits
are refused outright — a 128-bit row would hold fewer than 2 of them and the matrix degenerates.
Note the 8-bit Ops can never hit the "element smaller" branch, since 8 bits is the narrowest entry
in `DTYPE_BITS`.

**`num_bits_per_copy` is ignored by this Op** (`_make_trait` never reads it). The field is *disabled*
rather than hidden, so the absence is legible rather than mysterious.

**StMatrix shares the table.** `StMatrix8x8x16bOp` and `StMatrix16x8x8bOp` are `MCA_LDSM_SPECS`
entries with `store: true`; `mcaLdmatrixAtom` computes the same geometry and swaps SRC and DST, and
reports `addrSide` / `regSide` so the render, the greyed broadcast lanes, the broadcast check in
`run.js` and `make_tiled_copy_C`'s grid filter all follow the address side (DST for a store). Checked
against CuTeDSL for every dtype x `num_matrices` x transpose (90 `stsm-*` cases in `ldmatrix_atom`):
the 8x8 Op is exactly ldmatrix's two layouts swapped; the 16x8 Op's register side is
`LdMatrix16x8x8bOp`'s destination but its addresses are the plain form (kind `b8`), because the
ldmatrix's permutation exists to match this store; and it accepts `num_matrices = 1`, which the
ldmatrix rejects. `COPY_OP_MOVES` gives both RMEM→SMEM.

**tcgen05 TMEM load / store.** `MCA_TMEM_SPECS` holds the five shapes; `MCA_OPS` gets a `tmem_ld*`
and `tmem_st*` entry for each (kind `tmem`), and `COPY_OP_MOVES` gives TMEM→RMEM or RMEM→TMEM.
`mcaTmemAtom` is a formula, not a lookup: each shape's register TV map in 32-bit columns, then the
recast to 8/16-bit elements (leading value extent × k, every other stride × k, k = 32/bits), which
reproduces CuTeDSL's printed layouts exactly; 64-bit elements are not drawn. The TMEM side is
`(32, total):(0, 1)`: the warp addresses the block as a whole, so the tab draws it as one uniform
TMEM grid labelled lane / 32-bit column, rather than a thread-colored TV grid. The register side is
row-major over lanes × columns (`cellIndex`), like ldmatrix. `repeat` reuses the CopyAtom URL's
fourth field; the picker is rebuilt per shape (16x128b stops at x64, 16x256b at x32). Pinned by 370
`tmem_atom` cases (all five dtypes the tab draws) and executed through a real TMEM accumulator by
`gpu_check.py --tmem`.

**`LdMatrix8x16x8bOp` completes the family.** It loads 16 packed 4- or 6-bit values per 16 B row
(`unpack_bits` 4 / 6, PTX `.m8n16 .b8x16.b{4,6}x16_p*`) into 8-bit register slots. Its ownership
layouts equal `LdMatrix8x8x16bOp`'s for every dtype x `num_matrices` x `unpack_bits` (90
`ldsm-8x16x8b-*` cases), and CuTeDSL builds exactly that atom when `unpack_bits=None`, so it shares
the b16 geometry entry. `transpose` is `'forbidden'`: `mcaLdmatrixAtom` rejects it and
`mcaSyncLdsmControls` pins the control to False, mirroring `'required'`. `unpack_bits` stays fixed
to None like the other 8-bit Ops. Architectures (`gpu_check.py --ldmatrix`, compile-only per
`CUTE_DSL_ARCH`): the unpacking forms execute on GB200 and libNVVM rejects them for sm_90a, as it
does `LdMatrix16x16x8bOp` and `StMatrix16x8x8bOp`; `StMatrix8x8x16bOp` needs sm_90.

**The atom's tile is ROW-major in its own codomain** — flat = `m*N + n`,
`(matrixBytes/16)*num_matrices` rows of `128/elemBits` elements, one lane-addressed row per grid row.
That is why the viz passes `cellIndex` to `buildTVSVG`; the TV tab's tile is col-major and the
default would print the wrong number.

**Presets are data, not markup** (`MCA_PRESETS` + `mcaPresetButtons`), because they are FILTERED to
the selected Op by `mcaSyncPresets`. Twenty buttons for five unrelated instructions is a wall, and
only one Op's presets can ever apply. Adding an Op means adding rows, not editing the template.

Concretely: a copy-atom tab must NOT take a tensor layout, must NOT compute a partition, and must NOT
offer coalescing or bank-conflict checks. Those belong to the TV Layout tab, which already accepts a
data layout and renders both checks over the same grid.

Coalescing is measured per *instruction*, so the GMEM check needs a vector width — but it is
**derived, never asked for**. `tvVectorFeasibility(...).maxWidth(numV, cap)` returns the largest
divisor of `numV` for which every thread's W consecutive vids sit at W consecutive addresses (CuTe's
`upcast<W>` precondition). The value layout and the data layout already determine this between them.

**Vector width and `tensor_dtype` are one quantity, not two: bytes moved per thread per
instruction.** CuTe says so directly — a 128-bit copy of `half_t` recasts the tensor to a 128-bit
type, and the per-thread layout becomes one element wide. "4 adjacent `int8_t`" and "1 `uint32_t`"
are the same instruction, and the tool agrees (both report 1 issue / 1 sector / coalesced). The
consequence is that the hardware ceiling is a *byte* ceiling: `TV_MAX_ACCESS_BITS = 128`, the widest
single load on any current architecture. The derived width is capped there, so a thread owning 16
adjacent `half_t` gets 2 instructions rather than one fictional 256-bit access. Do not remove the
cap — without it the summary happily reported "a 1024-bit access".

Each check owns its own `tensor_dtype`, alongside its own data layout — they are independent
analyses of independent tensors. SMEM needs it because a bank is 4 bytes wide, so element size
decides which bank a cell lands in; GMEM needs it because sectors are counted in bytes. Do not
re-merge them into one shared selector.

The two checks are separate `<details>` sections in the TV tab, each with its own data-layout input
(`-tv-gmem-input` / `-tv-smem-input`), its own `tensor_dtype` (`-tv-gmem-dtype` / `-tv-smem-dtype`), and its own toggle button. They are
mutually exclusive at render time — turning one on clears the other. Render paths are
`renderTVCoalescedSVG` / `renderTVBankSVG`, sharing `tvResolveData(tabId, which, M, N, checkName)` and
`tvBuildGrid`; `setTVDataMajor(tabId, which, major)` fills whichever box's Row/Col-major button was clicked.

`mtcAtomSection(id, p, summary, bits)` takes the shipped `num_bits_per_copy` default as a
parameter. It has to: the default must divide the tab's default `layout_tv` value count, those
differ per tab, and `renderAllTabs` renders every tab with its shipped defaults — so a mismatch is
an error box before the user has touched anything. `partition_sd` passes 32; the other two take the
128 default.

### make_tiled_copy vs make_tiled_copy_tv

`_make_tiled_copy(atom, layout_tv, tiler_mn)` (`cutlass/cute/atom.py:1011`) is the *only* function
that builds a `TiledCopy`. Every public constructor computes those two arguments some other way and
calls it. The two tabs mirror that split: `make_tiled_copy` takes them literally,
`make_tiled_copy_tv` derives them via `raked_product` + `right_inverse`. Keep future constructors
(`make_cotiled_copy`, `make_tiled_copy_A/B/C/S/D`) as further `copy` tabs feeding the same viz.

**Tiler_MN is NOT required to match layout_tv's shape.** They describe different things —
`layout_tv`'s shape is `(num_threads, num_values)`, `Tiler_MN` is the `(M, N)` tile; they are linked
only through the codomain, since `layout_tv(tid, vid)` is a flat col-major index into the tile. CuTe's
only static asserts (`copy_atom.hpp:205-206`) relate `layout_tv` to the *atom*, never to the tiler.
Two ways the sizes legitimately differ:

- **Broadcast** — a stride-0 mode in `layout_tv` makes several threads read the same element, so
  `size(layout_tv)` is a *multiple* of `size(Tiler_MN)`. `make_tiled_copy_A/B(atom, tiled_mma)` does
  exactly this. Measured on an SM100: `MmaF16BF16Op` with a `(2,2,1)` atom layout gives
  `tv_layout_A_tiled` of size 1024 against a 32x16 = 512 tile — every cell claimed exactly twice.
  `mtcHasBroadcast` detects it via a zero in `flatten(layout_tv.stride)`.
- **Tiler_MN is a Tiler, not a shape** — its modes are *independent*, each an extent or a whole
  layout (`(8:1, 16:2)` selects a strided sub-tile), and the rank need not be 2. This means
  `parseLayout` is the WRONG parser for a tiler: it demands a single top-level `shape:stride` split
  and explicitly rejects a colon inside parens, so it would refuse `(8:1, 16:2)` — which is exactly
  how CuTeDSL prints a tiler (`tc.tiler_mn`), i.e. you could not paste one back. Use `mtcParseTiler`,
  which splits top-level commas and reads each mode separately. Tiler strides are accepted and
  reported but do not change the picture: they say where the tile's cells sit in the *tensor*, and
  this tab never involves a tensor.

### Warp-collective atoms in make_tiled_copy / make_tiled_copy_tv

Both tabs also take the six ldmatrix / stmatrix Ops (`MTC_WARP_OPS`); TMEM Ops are refused because
the generic constructors ignore the warp-to-lane-quarter rule (CuTeDSL builds a TMEM TiledCopy with a
stride-0 thread mode that describes no real copy; that belongs to a future `make_tmem_copy`).

- **layout_tv is the register side.** It is CuTe's reference layout — DST for ldmatrix, SRC for
  stmatrix. The address side is derived exactly as `tidfrg_S/D` do, by `mcabSideLayout`
  (`layout_tv ∘ right_inverse(atom_ref) ∘ atom_side`), the same function make_tiled_copy_A/B/C uses.
  `mtcComputeWarpTiledCopy` is the DOM-free entry point; `warp_tiled_copy` in the corpus diffs both
  side maps (and the decoded URL) against CuTeDSL's `layout_src_tv_tiled` / `layout_dst_tv_tiled`.
- **AtomNumThr = 32.** Tiled threads 32k..32k+31 are warp k's instruction; extra values per thread are
  extra issues. C++ asserts `TiledNumThr % AtomNumThr == 0` (`copy_atom.hpp:205`); CuTeDSL does not
  (a 16-thread ldmatrix TiledCopy comes back padded to 32 lanes), so the tab and `mtcDecodeURL` reject
  it and `tests/unit.js` pins that, since the oracle cannot.
- **Each side is drawn separately** with `buildTVSVG` over the col-major tile, which keeps every
  claimant: `.x1` / `.x2` ignored address lanes alias onto live ones and are drawn grey.
- **The address-row check is informational, not an error.** `mtcWarpRowCheck` reports whether every
  live lane's 16 B (R = 128 / bits elements) run along one tile axis, i.e. whether a plain row- or
  column-major SMEM tile hands each over as one row. Contiguity is really a property of the SMEM
  layout, which this tab does not have, so a non-axis run is shown in amber rather than rejected.
  `gpu_check.py --warp-tiled` executes every `warp_tiled_copy` case over both plain orientations, and
  on GB200 the check predicted all 31: 'n' cases run only N-major, 'm' cases only M-major, and the 6
  'none' cases are rejected by `cute.copy` in both (128-bit source alignment). No execution
  misplaced an element. The
  16×8 8-bit Ops address two 8-byte rows per lane, so even make_tiled_copy_A's correct layout splits
  there. Raked `thr`/`val` pairs cannot express the paired-column register order of a 16-bit
  non-transposed ldmatrix; the 32-bit `.x4` and the 16-bit `.x4.trans` cases can, which the presets show.
- **URLs** append `num_matrices, transpose` after the layouts only for a warp Op
  (`FEATURE_SPEC` optional 2), so SIMT links keep their five-field form. `mtcWriteAtom` rebuilds the
  per-Op num_matrices options before assigning and re-pins a required / forbidden transpose.

### make_tmem_copy

CuTeDSL implements `tcgen05.make_tmem_copy` in MLIR (`atom_make_tmem_copy`), so the port follows the
C++ it mirrors (`copy_traits_sm100.hpp`): `make_cotiled_copy(atom, (atom_t, atom_v), tmem.layout())`
with `atom_t = (32,4):(0, 32·DP)` and `atom_v = coalesce(upcast<bits>(ValID))`.

- **DP = 2^21 / bits** is one TMEM lane in element units (65536 for 32-bit, 131072 for 16-bit,
  262144 for 8-bit). Each Op's ValID is `(bits_per_lane × repeat, lanes):(1, DP_b)`; bits per lane are
  32 / 64 / 128 / 256 for 32x32b / 16x64b / 16x128b / 16x256b and 64 for 16x32bx2, whose halves sit in
  adjacent columns (`TMC_SHAPE_BITS`). Stores share their load twin's ValID and RefLayout, so the
  TMEM side is CuTe's reference layout for both directions.
- **`atom_t` is the lane-quarter rule.** Its stride 0 makes a warp's lanes share one address; its
  `32·DP` step gives warp w lanes 32w…32w+31. A tensor with fewer than 128 rows leaves the
  composition past the data, where CuTe's appended `1:0` makes the stride 0: the missing warps alias
  existing rows. The hardware does not follow that mapping: it keeps each warp in its own lane
  quarter whatever lane the address names. Measured on GB200 with a 64-row tensor and St/Ld32x32b:
  with warps 0–1 executing, lanes 64–127 stay untouched; with all four, warps 2–3 write copies of
  rows 0–63 into lanes 64–127, silently, and rows 0–63 still read back correctly. C++ CuTe asserts the
  quarter only in debug device builds (`copy_traits_sm100.hpp:399`); CuTeDSL does not check. The tab
  marks those cells and warns that only the warps whose quarter holds rows may execute the copy.
- **Port detail:** this repo's `composition` coalesces its left operand, which drops CuTe's appended
  size-1 `1:0` mode, so `tmcComputeCopy` appends a stride-0 mode with an extent covering the overflow.
  Without it the 24 short-tensor cases of the probe set kept the previous stride.
- **Validity** is CuTe's assert `coalesce(data ∘ tv_data.mode(1)) == coalesce(atom_v)` (the atom's
  addresses must exist in the tensor), compared by printed layout; the tab names the usual cause, a
  32-lane shape over 16 rows per quarter.
- **The per-thread picture** reuses partition_S/D's `psdTile2ThrFrg` over `zipped_divide(tensor,
  tiler)`, so register order matches `partition_S/D`. The `tmem_copy` oracle records each thread's
  register-side partition of the identity tensor (one layout plus a base per thread), and run.js
  checks every register's coordinate. `gpu_check.py --tmem-copy` writes every index through one
  make_tmem_copy and reads it back through another on real TMEM.
- **Capacity is a separate check.** TMEM has 128 lanes × 512 32-bit columns per SM and
  `tcgen05.alloc` gives at most 512 columns, so `tmcRequireCapacity` rejects a tensor reaching lane
  128 or 32-bit column 512 (512 float, 1024 16-bit, 2048 8-bit elements per lane). CuTe checks
  neither, so `tmcComputeCopy` stays a faithful port and the oracle still pins CuTe's output for such
  tensors. The common mistake, the 32-bit lane stride 65536 on a 16-bit tensor, puts rows past
  column 512; the error names the right stride (`tmcStrideWarning`).

### Highlighting a thread

Every tab that draws a TV partition — `tv`, `make_tiled_copy`, `make_tiled_copy_tv` and
`make_mma_atom` — takes a **Highlight thread** id, live on `oninput`, and must dim the same way: a dimmed cell keeps its
`T`/`V` labels in `#bbb` on `#f0f0f0`, the palette `buildTVSVG` uses. Highlighting is a **focus, not
a mask** — erasing the text instead (which `mtcRenderTileViz` used to do) made the rest of the tile
unreadable the moment a thread was picked, so you could no longer see what the highlighted thread was
interleaved *with*, which is the whole reason to pick one. An unclaimed cell is `—` in the same grey,
again as the TV tab draws it.

The mtc/mtv side adds two things the TV tab has no analogue for, and both should stay: `mtcReadHighlight`
**warns** on an out-of-range id and shows all threads, rather than silently ignoring it (the tile's
thread count is derived, so a stale id after an Op change is easy to hit); and `mtcRenderThreadPanel`
prints that thread's atom-by-atom `(m, n)` coordinates below the grid, which is where `FrgX > 1`
becomes legible.

`readHighlightTid(tabId, p, thrSize)` in **ui.js** is the one reader: empty means no highlight, and
anything out of range **warns** and shows every thread rather than being ignored. It used to be
`mtcReadHighlight` in `make_tiled_copy.js`, and moved when `make_mma_atom` became the third consumer
— a consumer in a *different scope* is exactly the drift `SIMT_COPY_OPS` was moved to ui.js to stop.

`tests/dom_smoke.js` drives all four setters with an in-range id, an out-of-range one and a clear —
the fields ship empty, so nothing else in the suite reaches those handlers.

The **`tv` tab is the exception on out-of-range ids.** `tvReadHighlight` dims *every* cell for a
thread or warp id that does not exist (and warns), because the TV tab's box is a pure focus
control and "show everything" would be indistinguishable from an empty box. It also has a second
filter, **Highlight value / values** (`tvParseVidHighlight`, DOM-free and unit-tested): an id or a
Python-style `start:stop[:step]` slice, clipped to `[0, numV)`. The two are combined into one
`(tid, vid)` predicate that all three TV render paths (plain, bank, coalesced) share; `buildTVSVG`
passes `(e.tid, e.vid)` to a predicate highlight, so tid-only predicates elsewhere are unaffected.
This replaced the bank check's own "All threads access V#" wave box: a wave is just one value id
across one warp.

**`make_tiled_mma` is deliberately NOT on this list.** Its focus box is one control whose unit
follows the Show TVs / Show Warps toggle, and it *masks* rather than dims — see that tab's section.

### Validation that CuTe itself skips

Everything below was verified against CuTeDSL on an SM100 — each failing case compiles and runs, and
is silently wrong.

- `mtcRequireAtomDivides` — `TiledNumVal % AtomNumVal == 0`. This one CuTe *does* assert. The message
  enumerates every `num_bits_per_copy` that would divide the given `TiledNumVal`.
- `mtcCoverageCheck` — `layout_tv` must fill `Tiler_MN` exactly. Tiler too big → the uncovered
  elements are never copied. Too small → `layout_tv` indexes into the next tile. Duplicate claims are
  an error **only when no stride is 0**; with a stride-0 mode they are intended replication, and the
  check instead requires the multiplicity to be uniform across cells. Getting this wrong rejects a
  legitimate `make_tiled_copy_A`.
- `mtcRequireCompact` (tv tab only) — `cosize() === size()` on thr_layout and val_layout.
  `make_layout_tv`'s docstring states this as a precondition and enforces nothing; `right_inverse` of
  a non-injective layout returns a *partial* inverse. The message distinguishes `cosize > size`
  (holes) from `cosize < size` (colliding coordinates).
- `mtcVectorizationCheck` — T0's first `AtomNumVal` vids must be a stride-1 run along one tile axis,
  which also tells you which major-ness the src/dst tensor needs. Note this depends on the tiler's
  *shape*, not just its size: reshaping `(8,16)` → `(16,8)` keeps the cell count but changes the
  strides `zipped_divide` produces and can break vectorization.

### make_tiled_tma_atom

TMA is not a per-thread copy: one thread issues the instruction with a logical *coordinate* and the
TMA unit does address generation, bounds handling and the swizzled SMEM write. So this tab has no TV
layout and no thread panel — `mtcRenderThreadPanel` has no analogue here, and the `TiledCopy`
wrapper's `layout_TV` is degenerate (`cta_t_map = 1` without multicast). The tab shares nothing with
the mtc/mtv tabs except ui.js's SRC/DST panes.

**Load and store share everything but direction.** `TMA_OPS` holds the plain `.tile` load
(`tma_g2s`, GMEM→SMEM) and store (`tma_s2g`, SMEM→GMEM). CuTeDSL hands both the same
`smem_layout` and `cta_v_map` (`atom_make_non_exec_tiled_tma_store`), and every `-s2g` oracle case
equals its load twin: same `num_val`, atom layout and coordinate tensor. `tmaComputeAtom` therefore
ignores the Op. `tmaRenderBoxViz` puts the GMEM grid in the SRC pane for the load and the DST pane
for the store; badges come from `COPY_OP_MOVES` through `syncCopyMoves`. The Op is an optional
sixth URL field (`make_tiled_tma_atom` and `tma_partition`); a URL without it means the load.
`tests/gpu_check.py --tma` executes the store for every `tma_atom` case (fill SMEM, fence the
async proxy, TMA store, compare GMEM bit-exactly). CuTeDSL 4.8 traces but cannot compile a TMA
copy over 128-bit elements, for either Op, so both TMA tabs leave `uint128_t` out of their dtype
picker and reject it from URLs (`TMA_UNSUPPORTED_DTYPES`, `tmaElemBits`): the tabs offer only what
CuTe supports.

**The box is inferred, never given.** `cta_tiler` picks the region; `smem_layout` picks the order and
swizzle; the descriptor falls out of the two. The pipeline is a port of
`include/cute/atom/copy_traits_sm90_tma.hpp` — `construct_tma_gbasis` (:735), `coalesce_256` (:676),
`fill_tma_gmem_shape_stride` (:858), `make_tma_copy_desc` (:929), `get_tma_tensor` (:152). The DSL
entry point (`cpasync/helpers.py:419`) only packs arguments for MLIR, so C++ is the reference.

**`sidx2gmode` is inferred numerically, not symbolically.** CuTe computes
`coalesce(composition(cta_v_map, right_inverse(slayout)))` over scaled-basis strides. Porting basis
composition into layout.js would be a large piece of machinery for a tool that only ever draws 2-D,
so `tmaInferBasisModes` reads the modes off the *function* instead: each mode's stride is the first
coordinate delta, extended while the block repeats. A composition of layouts is a layout, so the
greedy decomposition is exact, and because neighbouring modes merge only when their deltas agree the
result is already coalesced. A delta that moves along two axes at once means the composition is
undefined — that is a real error, not an inference failure. **This is why the GMEM tensor must be
flat**: every basis axis is then a plain mode index.

**Rank 2 to 5, tile in modes 0 and 1.** The GMEM tensor may be a flat `(M, K, L, ...)` of rank up to
5 (the descriptor limit); the CTA tiler stays rank 2, as in CuTe, where a rank-2 tiler composes with
modes 0 and 1 only. The tile therefore sits at index 0 of every later mode. Each untiled mode
becomes its own box-1 descriptor dimension and TMA coordinate (`1@2`, `1@3`, ...), never merged with
a neighbour even when contiguous; a mode of extent 1 gets stride 0 and no dimension. The CTA-tile
and SMEM panes are unchanged; the coordinate-tensor pane draws the slice at index 0 of modes 2+ and
says so. The `tma-*-batched*`, `rank4`, `rank5` and `tp-*-batched*` oracle cases pin all of this.

**Under a swizzle, CuTeDSL cuts and does not merge.** Two oracle-pinned rules the port originally
missed, independent of rank: (1) the tile's modes are never coalesced when a swizzle is present, even
contiguous ones under 256 elements; (2) the innermost mode is cut to its largest divisor no wider
than the swizzle width (24 floats under a 64B swizzle become 12), so the rest of the row is truncated
into further instructions. Without a swizzle, the `coalesce_256` merge stands.

**The swizzle is a picker, not text.** `CUtensorMapSwizzle` is a closed enum (NONE / 32B / 64B /
128B), so section 3 offers a `<select>` labelled with both spellings — the `Sw<B,M,S>` CuTe prints
and the byte width people think in. An inline `Sw<..> o ..` prefix in the smem_layout box is still
parsed, so a CuTe printout pastes verbatim, and when present it **overrides** the picker and says so
in an amber note. Do not remove the inline path (paste-verbatim was deliberate) and do not make it
silent (two controls disagreeing with no explanation is worse than either alone). The M == 6 (64B
base) form is deliberately absent from the dropdown: `get_tma_swizzle_base` constrains only B for it
and CUTLASS's assert message there is a copy-paste of the M == 5 one, so the correct S is not
knowable from the source — it still works if typed inline.

**The TMA swizzle triple is in BYTES; `applySwizzleOffset` is in ELEMENTS.** `upcast` on a
`ComposedLayout` deliberately leaves the swizzle alone (`include/cute/pointer_flagged.hpp:73`), so
`GMMA::Layout_K_SW128_Atom<half_t>` prints as `Sw<3,4,3>` while its layout is `(8,64):(64,1)` in
elements: base `2^M` bytes, width `2^B · 2^M` bytes. That is why `get_tma_swizzle_bits`
(`copy_traits_sm90_tma_swizzle.hpp:48`) can demand `M == 4` regardless of element type. Drawing one
over an element grid needs `M - log2(bytes per element)` — `Sw<3,4,3>` on `half_t` draws as
`Sw<3,3,3>`, which is the form the **Swizzle** tab takes. `tmaSwizzleInfo` does the conversion once
and reports both forms; do not "simplify" it away, and do not feed a byte-form triple to
`applySwizzleOffset`.

**Violations are reported, not thrown.** Most TMA constraints are host-side `assert()`s inside
`make_tma_copy_desc` — they vanish in a release build and are invisible from the DSL. Since the box
is still well-defined when they fail, they land in `issues[]` and are painted into the descriptor
panel next to the picture that caused them. Only genuinely uncomputable inputs throw: size mismatch
between smem layout and tiler, a non-permutation smem layout (`right_inverse` would silently return
a *partial* inverse and shrink the box), a non-composable smem/tiler pair, and `smem_rank == 0`
("Could not find a common tile-gmem vectorization"). This is what lets the majorness-mismatch preset
exist at all — see the preset rule below.

**Cell labels follow the same rule as every other tab: the input is always shown, `value` overlays
the mapping's output.** Here the input is the element's GMEM coordinate `(i, j)` — what the TMA
instruction actually carries — and it appears on *both* panes, so the same tuple found twice is the
copy: where the element starts and where it lands. `value` adds the mapped address per space: the
linear offset from the tensor base on SRC, and the *composed* SMEM layout's output on DST, swizzle
included, since that is what `slayout(coord)` returns. It defaults OFF, like every other tab's mode
toggle. To see the swizzle's effect, flip the swizzle picker to `none` and compare — that A/B is what
the picker being a first-class control buys.

Three earlier attempts here were wrong and are worth not repeating. (1) An accumulating toggle set
printed the *same number twice* on DST — `value` as the pre-swizzle offset and `index` as the SMEM
index, which are equal since `cells[i].smemIdx === i`. (2) Suppressing that duplicate per-cell only
hid it. (3) A `logical` / `physical` single-select fixed the duplication but invented a second
vocabulary for what `value` already means everywhere else in this repo. The lesson is that DST's
extra label must come from the *other* space (the GMEM coordinate), never a second SMEM-derived
quantity. A box-coordinate label was also dropped: colour already says which box row a cell is in,
and an element's index *within* an instruction is not something anyone looks up per cell.

**A swizzle needs a tile big enough to reach its source bits.** `Sw<3,4,3>` XORs byte-offset bits
`[7,10)` into `[4,7)`, so it does nothing at all until the SMEM tile spans 8 rows of 128B. In
elements that is 8x64 `half_t` but only 8x16 `uint64_t` — same swizzle, same 128B rows, a quarter of
the cells. (`uint128_t` is not offered: CuTeDSL cannot compile a 128-bit TMA.) This is why the small presets use wide element types, and why the DST pane header reports
how many cells the swizzle actually moved: `0 cells moved` means the picture is indistinguishable
from `SWIZZLE_NONE` and the tile, not the swizzle, is the problem. Keep the tab's defaults small —
`renderAllTabs` builds every tab on panel creation, and a 64x64 tile is ~8k SVG nodes per pane.

The floors here are **byte** alignments, not tile sizes: the innermost box row must be a multiple of
16B, and every non-innermost gmem stride must be a multiple of 16B. For `half_t` the smallest legal
single-instruction atom is a 1x8 tile moving 16 B.

**Two hardware rules CuTe does not check** are reported as errors in the descriptor panel, because
CuTeDSL builds these atoms and the GPU then rejects them (`tests/gpu_check.py --tma`). The TMA tabs
show only what the hardware runs:
- When a tile takes several instructions, instruction *i* writes SMEM at `i × box bytes`, and TMA
  needs 128B-aligned shared-memory addresses: anything but a multiple of 128B per instruction faults
  with `CUDA_ERROR_MISALIGNED_ADDRESS`, with or without a swizzle.
- Under a swizzle, the box row must be exactly as wide as the swizzle. The TMA unit swizzles as if
  every row were full width, so a narrower row lands where CuTe's compact SMEM layout does not
  expect it (wrong data, or an illegal address past the tile). The swizzle width is therefore the
  required row width, not a ceiling.
Cases marked `hw_invalid` in `tests/cases.json` must be flagged by the tab (`run.js`) and must fail
on the GPU (`gpu_check.py --tma`, each in its own process because a TMA fault poisons the context);
every other case must be clean and execute bit-exact.

**Viz order is box, then TMA tensor, then descriptor — and the descriptor ships folded.** It is
reference material (what `cuTensorMapEncodeTiled` was actually handed), not something you read on
every render, so its `.comp-viz-item` carries `collapsed` in the template. `attachVizCollapsibles`
now reads that class when choosing the chevron glyph, so any tab can ship a viz folded the same way.
Note the constraint violations are reported *inside* that folded panel, which is why the amber
warning under the Render button names the count — otherwise a fold would hide them.

**Draw the whole result; never a silent sample of it.** The TMA-tensor panel briefly carried a cell
budget that showed a corner, so a `(32,64)` tensor drew as `16x16` — a quarter of it, in the wrong
aspect, reading as a square tensor. `ui.js`'s `MAX_CELLS` already refuses anything genuinely
undrawable *with a message*, which beats a partial picture in both directions. The same reasoning
removed `tma_partition`'s `TP_MAX_CELLS`: atom resolution keeps realistic inputs small, and where it
cannot, an honest refusal is better than a fraction of the answer.

**The returned coordinate tensor is the GMEM-side one, never "the SRC one".** It is the source only
because the single Op supported so far is a load: `Copy_Traits<SM90_TMA_STORE>` has the same
`get_tma_tensor` (`copy_traits_sm90_tma.hpp:389`) built over the GMEM tensor, where GMEM is the
*destination*. The viz is labelled "TMA tensor (GMEM)" for that reason — naming it after the
direction would silently become wrong the moment the store Op is added, which is on this tab's own
roadmap. SMEM never has one; it is an ordinary layout over a flat buffer.

### tma_partition

**Hardware-valid only.** Every preset and the default is a real `make_tiled_tma_atom` +
`tma_partition` configuration with an oracle case (`tp-f32-usual-4pass`, `tp-f32-8pass`,
`tp-f32-mmajor-4pass`, `tp-bf16-production`, ...) that `gpu_check.py --tma` executes bit-exact,
including multi-pass tiles (an atom smaller than the tile). `tpHardwareIssues` warns when a
multi-pass tile moves a non-multiple of 128 B per pass, since pass *i* then lands on a misaligned
SMEM address; `run.js` holds it to the `hw_invalid` case `tp-f32-64B-passes`, which the GPU rejects.

The Op picker offers the same load and store as `make_tiled_tma_atom`. Both atoms are
`ThrID 1:0`, `Src = Dst = (1,N)`, and the split depends only on SMEM, so the partition is identical
(the `-s2g` oracle cases pin it). The Op changes only the `cute.copy` line in the result box.

Its own tab rather than a panel on `make_tiled_tma_atom`, because it is a separate call people reach
for on its own; a **flow collection** composing `make_tiled_tma_atom` + `local_tile` +
`tma_partition` is the eventual home for the end-to-end story.

**Its inputs mirror the real signature**, `tma_partition(atom, cta_coord, cta_layout, smem_tensor,
gmem_tensor)` — two *tensors*, not a tensor plus a list of Rest extents. They are entered **already
grouped**, i.e. in the `(TMATile, Rest...)` form the function actually receives: **mode 0 IS the
tile**, everything after it is Rest. Do not re-group inside the tab. An earlier version applied
`group_modes(x, 0, 2)` itself, which folded a stage mode into the tile — `((32,128),2)` came out as an
8192-element tile and tripped a spurious size assert on perfectly valid input.

One parser ambiguity to know: `parseValue` unwraps single-element parens, so a no-Rest tensor written
`((4,16))` is indistinguishable from `(4,16)`. The rule is therefore **a tuple mode 0 means "tile,
then Rest"; a scalar mode 0 means the whole layout is the tile** — which keeps the simple
`(4,16):(16,1)` form working while `((32,128),2):((128,1),4096)` reads correctly.

**Hue = which Rest element, brightness = which pass — on BOTH panels.** In tAgA a Rest element is a
tile; in tAsA it is a *stage*, since an SMEM tensor's Rest is the stage mode. Pinning tAsA at
`colorTV(0)` made two stages — two separate atom coverages — look identical. The hue index carries no
meaning beyond identity (it cycles every 8); it only separates.

**A cell is labelled with the coordinate that SELECTS it** (`tpSliceLabel`) — `[None, (0,0)]`, which
is what you would type at the copy. Mode 0 is the atom, so it prints `None` when the tile is a single
pass and `(None, i)` when it takes several; each Rest mode then contributes its own coordinate,
nested exactly as the mode is, so a Rest of `(8,15)` gives `(7,14)` rather than a flat 119. Invented
labels like `#0` / `st0` were unreadable without the source. `value` adds the GMEM coordinate (tAgA)
or the SMEM offset (tAsA) the region starts at.

**Cells are placed by GMEM COORDINATE, not by Rest-mode index** (`tpPlaceByCoord`). The panel has to
look like the tensor, with an atom's region merged into one cell — so a Rest mode that walks axis 1
must produce *columns*, whatever position it holds in the mode list. With tile strides `(1@1,1@0)` and
Rest `(8,15):(32@1,128@0)`, the 8 steps go along axis 1 and the 15 along axis 0, so the picture is
15x8 in atoms; index-ordered placement drew it 8x15, i.e. transposed. Cells landing off the atom
lattice, or an ordinary integer GMEM tensor with no axes at all, fall back to index placement.

**The drawing unit is one ATOM's footprint, not one element** (`tpAtomBlock`). Instruction `i` owns
SMEM offsets `[i*N, (i+1)*N)`, which for any sane SMEM layout is a rectangular band; the bands tile
the tile regularly, so one cell can stand for a whole pass. That is what makes real inputs drawable
*without* sampling: 120 tiles of a 4096-element tile is **120 cells**, against ~500k at element
resolution. When the footprint is not a clean rectangle `tpAtomBlock` returns null and the panel falls
back to elements, where `MAX_CELLS` applies as it does everywhere else.

The atom section presents the atom the way CuTe prints it — `ThrID: 1:0`,
`TV Layout Src = Dst = (1,N):(0,1)`, `Value type` — and asks for N, not a bit count. **You do not hand
a TMA atom `num_bits_per_tma`**; `make_tiled_tma_atom` derives it from the box it inferred, so the tab
reports the bit equivalent as output. Src == Dst holds for TMA load, multicast *and* store
(`copy_traits_sm90_tma.hpp:103, 261, 363`); mode 0's stride is degenerate (size-1 mode, so C++ prints
`1` and CuTeDSL prints `0` for the same map) and both copy tabs print the DSL's form.

`tAsA` and `tAgA` differ only in Rest — normally `((TMA,TMA_Iter))` against
`((TMA,TMA_Iter), 4, 2)` — because SMEM is one tile buffer while GMEM still carries its tile indices.
The grouping drawn in both panels is identical, since `layout_V` is built from `layout<0>(stensor)`
alone: GMEM contributes nothing to the ordering, it is only made to follow it.

**It does NOT use the SRC/DST copy panes**, and must not: `tma_partition` moves no data, so a
`SRC → DST` pair would assert a memory movement that is not happening. It draws the two *results*
stacked instead — `tAsA` above `tAgA` — and both in **tile coordinates**, sharing one colour map:
which instruction owns each element. `tAsA` is one tile, so it is a single colour when the tile is
exactly one atom and banded when it holds several. `tAgA` draws **every** tile of Rest, each
partitioned identically, with red boundaries between them — nothing is sliced, and that repetition is
the point, since `tma_partition` touches mode 0 only. This is the only Copy-scope tab without
`copyPanes`, which is why `tp` is absent from `initCopyPanes`'s prefix list.

**The results are computed, not described.** `tpComputePartition(sp, gp, numValSrc)`
holds the whole derivation, DOM-free, so it can be diffed against CuTeDSL;
`renderTmaPartition` only parses the inputs and draws what comes back. The tab runs the
actual pipeline —
`layout_V = logical_divide(right_inverse(smem tile), Layout<NumValSrc>)`, then
`coalesce(tensor.compose(layout_V), Shape<Shape<_1,_1>>)` per tensor — and prints the resulting
layouts with their strides. Verified character-for-character against CuTeDSL:

```
tAsA = ((4096,1),2):((1,0),4096)
tAgA = (((128,32),1),(12,2)):(((1@0,1@1),0),(32@1,128@0))
```

An earlier version synthesized the mode-0 string as `(NumValSrc, iters)`, which is wrong whenever
mode 0 does **not** coalesce to a flat pair — a transposed GMEM tile gives `((128,32),1)`, because its
sub-modes sit on different basis axes and `coalesce` cannot merge them. Only the SMEM side is
reliably flat. The `Shape<Shape<_1,_1>>` profile maps onto this port's `coalesce(layout, [1, 1])`.

Section 4 prints **only `tAsA` and `tAgA`** — the derivation (`inv_smem_layout`, `layout_v`,
`layout_V`) lives in the hint. A result box nobody reads is worse than a short one; the same applies
to the other tabs' result boxes when they grow.

**A stale id in `applyKeyParam` is invisible until someone opens a link** and then throws during
init, since it is not inside a try/catch. Renaming an input means updating three places — the tab
template, the tab's `exportX`, and `applyKeyParam`. This audit catches the miss:

```python
# every id applyKeyParam writes must exist in some tab template
ids  = re.findall(r'getElementById\(`\$\{tabId\}-([a-z0-9_-]+)`\)', applyKeyParam_body)
# NB: also resolve ids built as `${id}-${p}-suffix` (mtcAtomSection), or you get false positives
```

`tAgA`'s tiles are drawn in **canonical blocks** (tile `(r0,r1)` at rows `r0*T0`, cols `r1*T1`) rather
than at their true stride positions, so the picture stays a grid whatever the Rest strides are; the
cell labels evaluate the actual GMEM layout, so the truth is always in the numbers. Keep both panels
wide and short — they are stacked, so height is the scarce axis, which is why Rest defaults to 2x2
rather than 4x2.

The swizzle picker is present but changes nothing, on purpose: `get_nonswizzle_portion` strips it
first, exactly as when the box was derived. Two checks CuTe skips: the SMEM layout must be a
permutation (`right_inverse` of a non-permutation is a *partial* inverse, so `layout_v` would not
cover the tile), and `NumValSrc` must divide the tile size (`logical_divide` has to be exact).

Out of scope for now, each a clean follow-on: multicast (`domain_offset` is always zero while
`cta_layout = (1)`), TMA store, im2col, `gather4`/`scatter4`, `internal_type` recasts, and
rank > 2 tensors.

### partition_S / partition_D

`tiled_copy.get_slice(t).partition_S(tensor)` — a port of `copy_atom.hpp`'s `partition_S` (:368),
`tidfrg_S` (:221) and `tile2thrfrg` (:257). A **TiledCopy is the only source of a ThrCopy**, so the
tab decodes its exported URL and offers the equivalent parameters in a default-collapsed
Manual construction section. Decode from Pasteboard accepts make_tiled_copy, make_tiled_copy_tv and make_tiled_copy_A/B/C;
there is no manual URL field or Decode URL button. The active source URL lives in
`psdState.copyURL`, including a shipped default. A failed paste leaves the last valid copy intact.
Shared DOM-free `mtcDecodeURL` preserves the atom SRC/DST/reference layouts, atom thread/value
counts, TV map and actual tiler layouts (including their strides). The decoded constructor is
read-only through shared `mtcDecodedSummary`: constructor name, Tiler MN, tiled/SRC/DST
TV maps, and warp/thread/value/instruction counts match the constructor tabs. The legal memory-movement picker follows the decoded Op. `psdComputePartition` is
the DOM-free whole of the derivation; `renderPartitionSD` only parses and draws.

Export uses `partition_sd-url-<side>-<encoded copy URL>-<thread>-<tensor>`. The nested URL is
URI-escaped including hyphens so the outer key's delimiter cannot split it. `legacyInputs`
in FEATURE_SPEC keeps old eight-field constructor URLs working; setPSD converts those inputs
into the equivalent primitive TiledCopy URL. Manual construction uses distinct psd-manual-prefixed fields; no URL text input is reintroduced.

**The tensor is NOT pre-divided by the tiler, and thinking it is was the first design mistake.**
`tidfrg_S` runs `zipped_divide(tensor, Tiler_MN)` itself. The only requirement CuTe states is
`rank(tensor) >= rank(Tiler_MN)` (:223) — modes past the tiler's rank are never tiled, they just
come along and multiply Rest, which is how one TiledCopy partitions `gA` of shape
`(BLK_M, BLK_K, k)`.

The result box below Render prints `psdComputePartition`'s complete `partition` layout with the
active `partition_S` or `partition_D` name. A failed render clears the box so it cannot show a
layout from the previous inputs.

**The result is `((FrgV, FrgX), RestM, RestN, ...)` — rank 1 + rank(tensor), with Rest at TOP
level.** `partition_S` slices with `(thr_idx, _, repeat<rank>(_))` and CuTe's `slice` **splices** a
sliced tuple mode into its parent (`int_tuple.hpp`; `layout.js`'s `slice_` already matches, via the
`[].concat(...parts)` in its tuple branch). That is why CUTLASS's GEMMs write `tAgA(_,_,_,k)` rather
than `tAgA(_,(_,_),k)`, and getting it wrong would nest Rest one level too deep.

The three modes are the three levels of repetition, in order: **FrgV** is one atom invocation,
**FrgX** is how many atoms the thread issues inside one `Tiler_MN` tile, **Rest** is how many times
the whole TiledCopy is replayed to cover the tensor.

**Partition SRC/DST using the decoded atom's actual traits.** The conversion is
`right_inverse(ValLayoutRef).compose(ValLayoutSrc|Dst)`, with the atom's own thread/value counts
passed to `psdTile2ThrFrg`. SIMT maps coincide. Ldmatrix maps differ: SRC describes the address
lanes' view and DST describes the receiving registers' view. Keep the exact aliased layouts for
ignored address lanes; this is partitioning, not a transfer visualization that filters lanes.
Reference cases construct the decoded CuTeDSL TiledCopy and compare the partition layout at
every domain point plus the source base offset for every thread, for both S and D.

**`psdParseTiler` returns Layouts, not extents — the tiler's strides are load-bearing here.**
`mtcParseTiler` discards them deliberately (that tab draws a tile with no tensor under it, so a
stride has nothing to point into). This tab has a tensor, so `(4:1, 16:2)` genuinely makes tile 0
every other column. Same grammar otherwise, and for the same reason `parseLayout` is wrong for both:
it rejects a colon inside parens, which is exactly how CuTeDSL prints a Tiler. The parser accepts rank-3 tilers, but the partition visualization retains its explicit rank-2 tiler limit; CuTe only asserts `rank(tensor) >= rank(tiler)`.
`parse_tiler_mn` in `tests/gen_reference.py` is the Python twin and must stay in step.

**Partitioning matches the view CuTeDSL returns; copy execution is a separate operation.**
The previous implementation rejected SIMT values that do not form an axis-contiguous vector,
and rejected tilers that do not divide the tensor. Those checks changed the behavior of
partitioning. They are now nonblocking warnings: CuTeDSL still returns a layout, even if a
subsequent copy cannot use that width or the partition addresses beyond the tensor. The oracle
includes both cases. Shape/atom compatibility and the visualization's explicit rank limits
remain checked; no copy instruction is compiled or executed by this tab.

**Rest is TWO different things wearing one mode, and the viz separates them.** With a rank-2 tiler,
`zipped_divide(tensor, Tiler_MN)` puts into Rest both (a) the two modes that came from dividing
tensor modes 0 and 1, and (b) every tensor mode past the tiler's rank, carried through verbatim.
Those mean different things — (a) is where the tile sits in the (M, N) plane, (b) is the k-loop and
the pipeline stage — so `psdComputePartition` returns them as `sweepExtents` and `extraExtents` and
the tab draws one grid each. Three grids, one per level:

1. **One `Tiler_MN` tile**, tile-local, `(t, v)` per element — a thread's work inside the tiler.
   Read off `thrval2mn`, the same map the composition uses, so it is the partition's own tile rather
   than a parallel derivation of it.
2. **One cell per tile** over the (M, N) plane — Rest modes 0 and 1, with the extra modes pinned at
   0. Each cell carries the coordinate you would type at `tSgS(_, i, j)` and the tile's origin.
3. **One cell per untiled slice** — Rest modes 2 and 3. A strip when there is one, a grid when there
   are two. `value` shows the offset each step adds, which is what a k-loop actually advances by.

   **A single untiled mode is drawn as a ROW, not a column**, which is the one place this tab breaks
   the tool-wide "mode 0 runs down the rows". A lone mode has no second axis to be consistent with,
   so the only question left is which reads better: a k-loop — which is what one untiled mode almost
   always is — is read horizontally, the same orientation the MMA tabs draw K in, and it is the cheap
   axis since these panels are stacked. The cost is that mode 2 rotates from horizontal to vertical
   the moment a mode 3 appears; the cell labels are `(i)` against `(i,j)` and the header names the
   modes, so which one is on screen is never in doubt.

**Each grid prints the layout it draws**, in blue at the top of its own header — `tileLayout`,
`sweepLayout`, `extraLayout`, computed in `psdComputePartition` and taken straight off
`zipped_divide(tensor, Tiler_MN)`: mode 0, then mode 1 split at the tiler's rank. The three are a
*partition* of that layout, so together they are the whole tensor and nothing else, and reading them
top to bottom is the derivation. It is also the check that the pictures are what they claim: for
`(4:1, 16:2)` on `(4,32):(1,4)` the tile prints `(4,16):(1,8)` (stride 8 = the tiler's 2 times the
tensor's 4) and the sweep prints `(1,2):(0,4)` — one step of one column, which is the interleaving
grid 2 draws.

**The split is lossless, not a summary**, and that is the whole justification: `tidfrg`'s thread and
value modes do not depend on its Rest mode, so *every* tile is partitioned by the identical grid 1,
and every slice in grid 3 holds the identical grid 2. An earlier version drew the whole tensor at
element resolution — correct, but a 128x256 tensor is 32768 cells repeating one 16x64 picture 32
times, and it forced a rank-warning apology for any untiled mode. The three grids are 1024 + 32 for
that input. **Do not re-merge them.**

**The rank limits are the TAB's, not CuTe's, and the code says so.** CuTe asserts only
`rank(tensor) >= rank(Tiler_MN)` and caps neither. This tab requires a **rank-2 tiler** (grid 1 is a
2-D picture of one tile) and **at most 2 untiled modes** (grid 3 is a 2-D picture of them). Two is
not an arbitrary cut — the modes that survive untiled are the k-loop and the pipeline stage. Both
refusals name the grid as the reason and are pinned in `tests/unit.js`, since they are limits CuTe
does not have rather than validation it skips.

**The strided tiler is the case that proves grid 2 is not a block lattice.** With `(4:1, 16:2)` on a
`(4, 32)` tensor the two tiles' origins are `(0,0)` and `(0,1)` — tile 1 starts one column over and
interleaves, rather than starting at column 16. The origins are evaluated, never assumed.

**Grid positions come from the COMPACT layout of the tensor's shape** (`tilePosAt`), the same trick
`local_tile` uses: the picture never depends on the tensor's strides, so a non-injective or
transposed tensor cannot alias two tiles onto one cell. The `value` toggle shows the real layout's
output instead (`tileOffAt`).

**Grid 3 is HIDDEN, not skipped, when the tensor is exactly the plane.** `psdRenderExtraViz` still
renders its SVG into the hidden box, so the path runs on every render and `dom_smoke`'s
"pane is non-empty" check keeps covering it. A lone 1x1 cell is not worth showing; a render path
that only executes for rank-3+ inputs is worth testing.

**The thread box is OPTIONAL, and blank means "every thread".** A real `ThrCopy` is one thread, so
this looked like it had to be mandatory — but the layout `partition_S` returns is the *same for every
thread*: slicing `tidfrg` with an integer drops the thread mode whatever its value, which is the same
reason CuTe can give every thread the same static fragment type. Only `baseOffset` is per-thread, and
it becomes `null`. So blank draws grid 1 with nothing dimmed and every `T`/`V` slot showing, which is
a truthful picture rather than a fiction. `partition_abc` does the same, through `mtmBuildSVG`'s
existing `focus: null` path — a cell then lists every thread that touches it, which is how a
broadcast (`T0/V0` and `T64/V0` on one A cell) becomes visible. Both tabs still **blank their grids**
on a bad id, unlike `make_tiled_mma`, whose focus box re-reads on every keystroke and must survive
typing; these read only on Render. `dom_smoke` drives blank / valid / out-of-range / non-numeric /
blank again on both, since every preset passes a concrete id and nothing else reaches the unfocused
branch.

**There is ONE tensor box, and its label follows the S/D toggle.** Two boxes implied you were
describing a copy; you are not — `partition_S` and `partition_D` are separate calls that each take
one tensor. `layoutInputField` is still the component (per the layout-input convention); the label
just carries two `<span id>`s that `psdSyncSideField` rewrites.

**No result box.** The returned layout goes to `updateOuterTabLabel`, the same place `Divide` and
`LocalTile` put theirs — the three grids are the answer, and a box restating the derivation under
the last input was a wall nobody reads. `updateRankWarning` covers `layout_tv` and `Tiler_MN` only;
the tensor is exempt because nothing flattens it (grid 2 and grid 3 between them draw every mode),
and a rank-2 tensor under a rank-2 tiler is the ordinary case anyway.

`tests/run.js` pins `tidfrg` **indirectly and completely**: CuTeDSL exposes only the per-thread
slice, so the reference records the partition layout plus the base offset of **every** thread, and
the port must reproduce all of them. Those offsets are exactly `tidfrg`'s thread mode and the layout
is its other two modes, so nothing of it is left unchecked. Offsets come from the identity tensor
(an ordinary tensor's iterator is a runtime pointer, unreadable at trace time), the layout from a
pointer tensor so the strides are integers — the same split `run_local_tile` uses.

Out of scope for now, each a clean follow-on: `retile_S` / `retile_D` (the same tab, a third
button), the ldmatrix atoms (which is what would make S and D actually differ, and needs
`mtcReadAtom` to grow a second atom shape), and basis-strided tensors — `make_identity_tensor` +
`partition_S` is how CUTLASS builds a predicate tensor, and every op in the pipeline
(`zipped_divide`, `composition`) is on the basis-safe half of the table above, so it is mostly a
matter of parsing and an origin coordinate.

## The MMA scope

### The "Alternative View" (both MMA tabs)

A `.view-toggle` under each MMA tab's title, **off by default**, that re-lays the operand grids as
the picture a matrix multiply is normally drawn as — `(M,K) x (K,N) = (M,N)`:

```
   .           B (K x N)
   A (M x K)   C (M x N)
```

so A's K axis lines up with B's, and B and C share a column so their N axes line up. Three things
worth knowing before touching it:

- **It is DOM order and one tile argument, nothing else.** Each row of grids is wrapped in a
  `.mma-group` (its own 2-column grid, `grid-column: 1 / -1` so it spans `.comp-results`), holding a
  `.mma-q-spacer` plus the three `.comp-viz-item`s tagged `data-q="a|b|c"`. Toggling adds `.mma-alt`
  to the results container; CSS then shows the spacer and sets `order` 1..4. No markup is
  regenerated, so the collapse / fullscreen / zoom buttons keep working on the same elements. The
  **empty top-left cell is load-bearing** — it is what puts B above C instead of beside A.
- **B is only drawn transposed; the layout is untouched.** `make_mma_atom` hands `buildTVSVG` the
  tile `(K, N):(N, 1)` instead of `(N, K):(1, N)`, which re-reads the same offsets with the axes
  swapped; `make_tiled_mma` transposes the already-built grid (`mtmTransposeGrid`), so the cell
  objects are literally the same ones. `tests/unit.js` compares the two drawings **cell for cell**
  rather than trusting this.
- **A transposed pane must pass its own `cellIndex`.** Both builders default the `value` overlay to
  the col-major position of the grid they were handed, which after the swap is `k + n*K` where the
  layout's output is `n + N*k`. This is the same trap the ldmatrix atom hit; `mtmBuildSVG` gained an
  `opts.cellIndex` for it, matching `buildTVSVG`'s.

### make_mma_atom

`cute.make_mma_atom(op)` — note it takes **only the op**. Unlike `make_copy_atom` there is no dtype
argument: an MMA's input and accumulator types are part of the instruction, so they live on the Op.

**An MMA Atom is the exact analogue of a Copy Atom**, with one structural difference that drives the
whole tab. A Copy Atom has two TV layouts (`src`, `dst`, plus `ref`) over **one** tile. An MMA Atom
has three — `A`, `B`, `C` — over **three different tiles**, because the instruction reads two operands
and accumulates into a third:

| | over | for m16n8k16 f16 |
|---|---|---|
| `tv_layout_A` | (M, K) | 16x16, 8 elements/lane |
| `tv_layout_B` | (N, K) | 8x16, 4 elements/lane |
| `tv_layout_C` | (M, N) | 16x8, 4 elements/lane |

The viz mirrors that shape: **A and B sit side by side** in the two columns `.comp-results` already
provides, since they share the K axis and differ only in the M/N extent — B visibly having none is the
point. **C spans the full width below them** via `.comp-viz-span` (the general form of the older
`.comp-viz-complement` rule), because it is over a different pair of axes entirely and is what the
epilogue has to deal with.

For the warp atoms, all three are **bijections** — `size == cosize` — so every cell is owned by
exactly one lane and there is no broadcast at the atom level. WGMMA descriptor operands are
broadcasts instead (see below). That is asserted for all 28 cases, and it is why the viz passes
neither `dimTids` nor `cellIndex` to `buildTVSVG`: nothing is disabled, and these tiles are col-major
in their own codomain, which is the builder's default. (Contrast the ldmatrix atom, which needs both.)

**This tab is a TABLE, and that is the correct port.** CUTLASS defines these layouts as hand-written
`MMA_Traits` specializations — literal `Layout<Shape<...>, Stride<...>>` typedefs, one per instruction
(`include/cute/atom/mma_traits_sm80.hpp:78`). There is no arithmetic to port, because an MMA atom is a
hardware fact rather than a computation: it is the PTX register signature transcribed into layout form.
`mma.sync.aligned.m16n8k16` takes `{d0..d3}, {a0..a3}, {b0,b1}, {c0..c3}`, and that *is* 8/8/4 elements
per lane in f16. Do not try to derive `MMA_ATOM_TABLE`; extend it from CuTeDSL and add cases.

**The warp layouts depend only on `(op family, K)`** — 16 valid parameter combinations collapse to 6 distinct
triples. `ab_dtype` does not matter (half_t vs bfloat16_t, e4m3 vs e5m2 are identical) and neither does
`acc_dtype` (an f16 accumulator packs the same four values into two registers instead of four — that
changes the register count, not the map). The layouts are stated in units of ELEMENTS, and how many
elements pack into a 32-bit register is fixed by the family.
`run.js` enforces this rather than trusting it: any two cases sharing an `op|K` key must produce
identical layout strings. `MMA_C_LAYOUT` is a separate constant because C is invariant across
*everything* here, K included.

**Warp scope: `cute.nvgpu.warp`, and within it the three DENSE `WarpMmaOp` subclasses** — `MmaF16BF16Op`,
`MmaTF32Op`, `MmaFP8Op`. Two separate exclusions, for two different reasons:

- `MmaF16BF16SparseOp` is the fourth `WarpMmaOp` subclass and traces perfectly well, but it is left out
  because **the tab could not draw what distinguishes it**: `MmaAtom` exposes no metadata (E) layout,
  only A/B/C, and its A layout is over the *logical* (M, K) tile — cosize `M*K` — so the 2:4
  compression is invisible in the only thing shown. Re-adding it is a `MMA_ATOM_TABLE` entry plus a
  `sparse_metadata_format` control (which changes no layout, and neither does `acc_dtype`). The
  layouts, traced from CuTeDSL, are:

  ```
  'f16bf16_sparse|16': A '((4,8),(4,2)):((64,1),(16,8))'        B '((4,8),(2,2)):((16,1),(8,64))'
  'f16bf16_sparse|32': A '((4,8),(4,2,2)):((64,1),(16,8,256))'  B '((4,8),(2,4)):((16,1),(8,64))'
  ```

  C is `MMA_C_LAYOUT` as always. `kDomain` is `[16, 32]`; `sparse_metadata_format` is
  `{TID, REG_OFFSET}` from `cutlass.cute.nvgpu.warp.mma.SparseMetadataFormat`.
- `MmaMXF4Op` / `MmaMXF8Op` / `MmaMXF4NVF4Op` / `MmaMXF8F6F4Op` subclass `MmaOp` *directly*, not
  `WarpMmaOp` — `issubclass(MmaMXF4Op, WarpMmaOp)` is `False` — and are sm_120-only, so constructing
  one on an sm_100 box raises `expects arch to be one of [sm_120a, ...]`. No oracle could be
  generated, so they are absent rather than shipped untested.

The `WarpMmaOp` subclass check is the structural boundary; "can the three grids show what makes this
Op different" is the editorial one. Both matter when deciding whether a new Op belongs here.

**Hopper WGMMA in the atom tab.** The `make_mma_atom` editor also accepts
`warpgroup.MmaF16BF16Op`, `MmaF8Op`, and `MmaI8Op`. Their traits live in
`MMA_WARPGROUP_OPS`, separate from `MMA_WARP_OPS`, and both are registered together in
`MMA_ALL_OPS`, which is what every MMA editor lists. No consumer opts in or out: see
"Every MMA tab supports every MMA atom" below.

`mmaWarpgroupAtom` is DOM-free. Its traits come from CuTeDSL / CUTLASS SM90 GMMA:
ThrID is 128:1, M is 64, K is 16 (F16/BF16) or 32 (FP8/INT8). Floating-point
N is an editable number input: 8..256 by 8; INT8 allows 8, 24, and multiples of 16 through 256.
Control synchronization preserves typed N values, including invalid ones; constructor validation
rejects illegal N with an error and clears the visualization instead of choosing a fallback.
INT8 currently offers SMEM A only: CuTeDSL 4.8 rejects register A at `cute.gemm`
verification (`expects si8/ui8, got i8`). FP16/BF16 and FP8 support both sources.
The register A templates and C's repeated eight-column value mode are checked
for every supported N. Dtype and supported major-mode variants are included
in the oracle corpus. SMEM TV layouts have a zero thread stride, broadcasting
the complete logical operand; do not count those values as per-lane registers.

The A/B/C panes stay shared. RMEM uses `buildTVSVG`; SMEM uses
`buildColoredLayoutSVG` with one color, no default cell labels, and optional logical offsets.
Badges identify actual memory spaces, and thread highlighting affects RMEM only.
There is no supplied SMEM tensor layout in this constructor, so this view does
not claim to draw physical addresses or swizzling. Default display transposes
M-major A or N-major B; Alternative View fixes A/B/C to MK/KN/MN.
User-facing mode labels name the operand axis (M for A, N for B); constructor
state and URLs retain CuTe's shared `MN` enum value. Both projections
preserve the underlying TV codomain, including the value labels.

The legacy four-field atom URL is preserved. WGMMA appends five fields:
`N, a_src, a_major, b_major, b_dtype`. Validate the complete constructor before
writing controls. Rebuild major-mode options after changing A source and before
assigning an imported major mode. Rendering, export, clipboard decode and named
variables use the same constructor computation.

`tests/gen_reference.py` traces WGMMA in a separate SM90a process, because the
DSL architecture gate rejects its construction on Blackwell. It checks broadcast
threads and every logical value separately instead of storing 128 identical copies
of every SMEM element. RMEM maps are compared pointwise over their entire domain.
The execution gate is `python3 tests/gpu_check.py --warpgroup` on a Hopper node;
`--compile-only` only checks lowering and does not satisfy that execution gate.
Blackwell `tcgen05` remains outside this tab because its accumulator is in TMEM.

**Per-Op `<select>`s must be repopulated before their value is assigned**, and `mmaSyncControls`'s
`fill()` assigns the fallback EXPLICITLY (`sel.value = ok ? want : String(values[0])`) rather than
leaning on the browser auto-selecting option 0 after an `innerHTML` swap. Without that the first
render reads `''` and `parseInt` gives `NaN` — which `renderAllTabs` hits immediately, since the
template ships those selects empty. Same hazard and same shape of fix as `syncCopyMoves` and
`mcaRenderOpParams`.

**It takes a Highlight thread id**, same control and same convention as the `tv` / `make_tiled_copy` /
`make_tiled_copy_tv` tabs (`readHighlightTid`, live on `oninput`, out-of-range warns). All three
grids highlight together, which is the point: lane 5 owning 8 cells of A, 4 of B and 4 of C — the
per-lane counts the result panel prints — is one fact spread over three tiles. `buildTVSVG` already
took a `highlightTid`; the tab was passing `null`.

**Where this meets the Copy scope.** `tv_layout_A` is exactly what `make_tiled_copy_A(atom, tiled_mma)`
hands to a copy as its `layout_tv`, and since every ldmatrix trait sets `RefLayout = DstLayout`, the
copy's destination *is* this fragment. So the ldmatrix story in `make_copy_atom` reads backwards from
here: the MMA declares the fragment, and `right_inverse(Ref) o Src` solves for which lane must supply
which address. The MMA atom is the fixed point.

#### tcgen05 atoms (Blackwell, SM100)

`MMA_TCGEN05_OPS` registers `tc_tf32`, `tc_f16bf16`, `tc_i8` and `tc_f8f6f4`. Their URL extends the
WGMMA tail: `[op, ab, acc, K, N, A source, A major, B major, B dtype, M, cta_group]` (11 fields;
TF32 spells its implied types `na`).

**Layouts are one closed form**, unlike the warp table: `thr_id = cg:(cg==1 ? 0 : 1)`,
`A = (cg,(M/cg,K)):(M/cg,(1,M))`, `B = (cg,(N/cg,K)):(N/cg,(1,N))`, `C = (cg,(M/cg,N)):(M/cg,(1,M))`.
A sweep of all 35,328 parameter combinations through CuTeDSL 4.9 (11,808 accepted) found the layouts
depend only on M, N, K and the CTA group, never on dtype, A source or major modes; the committed
`tcgen05_mma_atom` corpus checks a representative grid plus every variant kind.

**The thread mode is the CTA.** One thread issues `tcgen05.mma`; for `CtaGroup.TWO` the two CTAs of
a pair each own rows `[v·M/2, (v+1)·M/2)` of A and C and `[v·N/2, (v+1)·N/2)` of B. So the tab draws
tcgen05 operands with the unit renderer in a `cta` mode, and — unlike a WGMMA descriptor, which
broadcasts across threads and stays a uniform tile — a tcgen05 SMEM operand is coloured by owner,
because each CTA stages its own half.

**The Op domain is the hardware's, not the trace's.** `gpu_check.py --tcgen05` executes each offered
configuration (A/B staged in SMEM or A stored to TMEM, warp 0 of the leader CTA issuing, an mbarrier
commit to each CTA, TMEM read back and compared exactly). CuTeDSL's trace accepts three things the
hardware or compiler rejects, so `mmaTcgen05Atom` refuses them with the reason:
- `bfloat16_t` with a `half_t` accumulator — illegal instruction;
- I8 with `CtaGroup.ONE` and N = 40, 56, … — illegal instruction (above 32, N % 16 == 0);
- I8 with A in TMEM — `cute.gemm` verification wants `si8`, gets signless `i8` (as WGMMA INT8 register A).
`CtaGroup.TWO`, M = 128 with A in TMEM is withheld: CuTeDSL gives each CTA a 128-lane A fragment for
its 64 rows and the GPU result disagrees. F6/F4 operands of `MmaF8F6F4Op` are sub-byte and not yet
GPU-checked, so only its 8-bit types are offered. A 16-bit accumulator is not packed in TMEM (one
value per 32-bit column, stride 2 in 16-bit units); the GPU check reads it as 32-bit words.

**Interim scope.** `MMA_TCGEN05_OPS` is part of `MMA_ALL_OPS`, so every MMA picker lists it, but only
the editors in `MMA_TCGEN05_TABS` (make_mma_atom) decode it: `mmaDecodeAtomInputs(inputs, {tcgen05})`
and `mtmDecodeConstructor` refuse it by name elsewhere, before any control is written. The rule that
a new atom reaches every MMA tab in one change still applies; this is the first step of that change.

**Cell-label modes.** make_mma_atom and make_tiled_mma share `MMA_MODE_LABELS` (TVs / Warps /
Warp Groups / CTAs). A mode that names no unit of the atom is disabled rather than hidden. In
make_mma_atom, Show TVs keeps `buildTVSVG` (a dimmed cell keeps its labels); the unit modes use
`mtmOperandGrid` + `mtmBuildSVG`, and the highlight box keeps its id (`mma-highlight-tid`) in every mode.

### make_tiled_mma

`cute.make_tiled_mma(op_or_atom, atom_layout_mnk, permutation_mnk)` — the MMA counterpart of
`make_tiled_copy`. Unlike `make_mma_atom` this is a **derivation, not a table**: a port of
`TiledMMA::thrfrg_A/B/C` (`include/cute/atom/mma_atom.hpp`), so it has to be right for arbitrary
inputs rather than for a fixed list. `mtmComputeTiledMma(atom, atomLayout, perm)` is the DOM-free
whole of it; `renderMakeTiledMma` only parses and draws.

**WGMMA uses the same derivation with the atom's own ThrID.**
`mtmComputeTiledMma` reads `atom.thrId` instead of hardcoding 32 threads. It reports
`atomThreads` and `atomGroups`, while `warps` still counts physical 32-thread warps
for existing callers. A WGMMA `(2,1,1)` tiles two 128-thread groups, eight warps and
256 threads over `(2*M_atom,N_atom,K_atom)`.

All three modes are available for WGMMA: Show TVs, Show Warps, and Show Warp Groups.
The focus field follows the mode (thread, physical warp, or cooperative group).
Register entries retain physical warp IDs; the group renderer derives WG IDs from
thread indices and the atom width. A descriptor operand stays uniformly colored
in every mode. `mtmOperandGrid` visits one representative thread per descriptor
atom to avoid materializing 128 identical entries for every SMEM cell; its logical
TV layout still retains the broadcast mode. The oracle checks every SMEM thread
offset and every value of each group's descriptor partition. RMEM partitions are
checked for all threads and values. Repetition boundaries share `mtmRestOverlay`;
SMEM rendering uses `buildColoredLayoutSVG` with its overlay callback.

A/B default orientation follows M-major A / N-major B. Matrix view fixes MK/KN/MN,
including the codomain used for value labels. Badges follow actual operand space;
B's dtype may differ from A for FP8 and INT8. K replication still represents partial
accumulators, with no automatic reduction.

The standalone tab decodes both MMAAtom URLs (section 1) and complete TiledMMA URLs
(section 2). Both forms validate the prospective constructor before modifying
controls. The complete WGMMA URL keeps the six legacy fields and appends
`N, a_src, a_major, b_major, b_dtype`. Named variables accept and preview both
scopes. `mtmDecodeConstructor` decodes either family for every consumer. Dependent
source/major options are rebuilt before assigning imported values.

H100 execution checks cover representative group replication, explicit thread
ordering, mixed dtypes, supported major modes and tile repetition. Fine-grained
row permutation with canonical SMEM A hit a CuTeDSL 4.8 descriptor compiler error;
the same nontrivial permutation executes correctly with RMEM A. The constructor's
logical view does not validate a particular physical SMEM descriptor layout.

**The two arguments do different things, which is why the tab draws two rows.**
`atom_layout_mnk` counts atoms — warps for warp MMA, warp groups for WGMMA.
The tile grows to `(M_atom*aM, N_atom*aN, K_atom*aK)` and each group covers one atom-sized area. `permutation_mnk` says what tile each mode is *really* over: bigger
than the warps cover and the whole warp pattern **repeats**; a non-trivial layout and the rows the
warps land on are **permuted**. The top row is the same derivation with `perm = (_, _, _)`, computed
by the same function — showing it against a separately-written baseline would be a second
implementation to keep honest rather than a comparison.

**The pipeline, per operand, over its own two axes:**

```
T = (TileX, TileY):(1, TileX)             the tile, col-major
T = logical_divide(T, (permX, permY))     the permutation
T = zipped_divide(T, (AtomX, AtomY))      ((AtomX,AtomY),(RestX,RestY))
T = composition(T, (AtomLayout_TV, _))    ((ThrV,FrgV),(RestX,RestY))
T = zipped_divide(T, (_, (ThrX, ThrY)))   split Rest into thread + value
```

reassembled with the thread modes in **VMNK order**, matching `thrfrg_A` (`mma_atom.hpp:291`) step
for step. The mode an operand does not depend on gets a **stride-0** entry, not an absent one — a
layout is a total function over every thread of the TiledMMA — and that is exactly what makes A
broadcast across the N warps, B across the M warps and C across the K warps. It is also literally
what `get_layoutA_TV`'s `atile` does. `spec.pm` indexes `permutation_mnk` (0=M, 1=N, 2=K) while `spec.bcast` indexes
the assembled VMNK tuple where 0 is V, so A broadcasts at **2**; getting that off by one swaps A's
and B's tiling and is what the differential test caught first.

**Then compose the thread mode with `right_inverse(make_layout(thr_layout_vmnk, complement(thr_layout_vmnk)))`**
— exactly the C++ expression `mma_atom.hpp` builds. It is spelled out rather than written as
`left_inverse`, because CuTe's `left_inverse` uses a different construction that agrees only on a
bijection (see "left_inverse / right_inverse"). Without it the thread mode is indexed by the
`(v,m,n,k)` coordinate rather than by thread *index*, which is the same thing only while
`atom_layout_mnk` is plain column-major. `(2,2,1):(2,1,4)` reorders which warp is which and is the
only reason that step exists. `thr_layout_vmnk` itself must be a **bijection** — a stride-0 mode
would make two warps the same warp, `right_inverse` would return a *partial* inverse, and half the
threads would silently vanish from the picture. CuTeDSL accepts it; this rejects it with the reason.

**A blank `atom_layout_mnk` means `(1, 1, 1)`, not an error.** Both it and `permutation_mnk` are
*optional* arguments of `cute.make_tiled_mma` — the signature is
`make_tiled_mma(op_or_atom, atom_layout_mnk=(1,1,1), permutation_mnk=None)` — so an empty box means
the argument was omitted and should resolve to the DSL's own default. `permutation_mnk`'s blank
already meant `None`; `atom_layout_mnk` used to throw, which made the two boxes disagree about what
empty means. Blank now gives `(1,1,1):(0,0,0)`, identical to typing it. The placeholder shows the
value so the box says what it will do. Shared with `partition_abc` through `mtmParseAtomLayout`,
so the MMA tabs agree.

**`mtmCompactStride` is not `prefix_product`.** `cute.make_layout(shape)` gives a size-1 mode stride
**0**, not the running product, and that is why `(2,2,1)` reaches `thr_layout_vmnk` as
`(32,2,2,1):(1,32,64,0)`. Unobservable in the map, but the tab prints the layout next to one a user
may have copied out of CuTeDSL, so it should be the same string.

**C is where CUTLASS contradicts itself, and the C++ names the cause.**
`get_layoutA_TV` (`mma_atom.hpp:416`) and `get_layoutB_TV` (`:438`) each insert an `atile` / `btile`
step — literally `make_layout((aM, aN), (1, 0))` and `(0, 1)` — that adds the VMNK mode their operand
does not depend on as a **stride-0** entry. `get_layoutC_TV` (`:399`) has **no equivalent**: it
composes `thrfrg_C`'s thread mode, size `32·aM·aN`, straight against a `thridx_2_thrid` of domain
`32·aM·aN·aK`, and composing with a larger identity *extends the last mode* rather than adding one.
So the K factor lands on ThrN's stride. It only shows when both `aN > 1` and `aK > 1`: `(2,2,2)`
reports `((4,8,2,4),..):((64,1,16,256),..)`, sending the k=1 warps to a second copy of C outside the
32x16 tile. `partition_C` on the same object disagrees and is what a kernel actually calls — thread
128 gets exactly thread 0's cells, because the K warps hold **partial sums** of one accumulator. So
this port gives C the same stride-0 treatment A and B get, the `tiled_mma` corpus uses
`partition_A/B/C` as its oracle throughout, and `run.js` compares the C *string* only where
`aN === 1 || aK === 1` — pinning the divergence as a known boundary rather than exempting C.

**The viz is its own builder (`mtmBuildSVG`), not `buildTVSVG`**, because it needs three things that
builder does not have: whole-warp labels (`W0`, `W0,W2`, `ΣW0..W1`), dimming by **warp** rather than
by tid, and red lines on the Rest boundaries. `mtmOperandGrid` is the data model — per cell, the
`(t, v, w)` entries that own it plus the `rest` index, which every entry of a cell shares because the
rest modes live on the value side.

- **Show TVs / Show Warps** is one toggle over both rows. TVs is make_mma_atom's picture; Warps drops
  `TxVx` and names warps instead.
- **One focus box, whose UNIT follows the toggle.** It is `Warp id` in Warps mode and `Thread ID` in
  TVs mode; `MTM_FOCUS[mode]` carries the label, placeholder, hint and the noun the error messages
  use, and `mtmSyncFocusField` moves them with the toggle. The label TEXT lives in its own `<span>`
  inside the `<label>`, because that sync writes it with `textContent` — which would otherwise eat
  the `infoIcon` sitting beside it. Both this hint and the Cell-labels one live behind an `(i)`
  rather than as standing paragraphs: they explain a control you understand after reading them once,
  so they should not cost column height on every visit. The question is always "which unit am I
  looking at" — only the unit changes — so a second box would be two controls for one idea, and one
  whose label lied half the time would be worse.
- **The filter is the same in both modes and drives all six grids**: only the cells that unit touches
  stay coloured, in `colorTV(focus)` so its region is the same hue in A, B and C. Everything else goes
  flat grey **and loses its label** — once you have picked a warp, every other name on screen is
  noise. (This reverses the `mtcRenderTileViz` "focus, not a mask" rule *for this tab only*, and
  deliberately: there a dimmed cell still had to say which thread owned it, here the grid you are
  reading is the shape of one unit's region.)
- **`mtmBuildSVG` has four cell states and their ordering is the design.** Not touched → grey and
  blank. Touched but in a Rest copy → the same hue at `fill-opacity: 0.35`, because the warp pattern
  really does repeat across the permuted tile and greying it would say otherwise. A Rest copy with
  nothing focused → grey but still labelled, which is the bottom row's own question. Otherwise full
  colour. So `dimRest` **softens** under a focus rather than overriding it.
- **Blank is a real setting, and the default.** `mtmWarpLines` then stacks every warp that touches a
  cell, one per line, exactly as `mtmTvLines` lists its `T/V` entries — which is how a broadcast (A
  across the N warps) and a reduction (C across the K warps) become visible as several names in one
  cell. Past `MTM_MAX_WARP_LINES` (4) it collapses to `mtmWarpLabel`'s single compact line, because
  more lines than that stops being read and starts being decoration. With a focus set, a TV cell
  shows only that thread's slot, so you read *which value* landed there.
- **Only C gets `Σ`.** `mtmWarpLabel`'s `sum` flag is set from `side === 'c'` and controls both the
  prefix and the `+` vs `,` separator. Nothing accumulates into A or B — several warps on an A cell
  are *readers* of one value — so their collapsed form is `W0..W7` / `W0,W2,W4`, never `ΣW…`. Pinned
  in `tests/unit.js`.
- **An illegal focus id is an ERROR, not a warning**, and the box is a plain `type="text"` (no
  spinner), so `mtmReadFocus` has to reject non-numeric input as well as out-of-range. The count is
  derived from `atom_layout_mnk`, so a stale id after changing it is easy to hit, and silently
  ignoring the value would leave the wrong picture up with no explanation. It still **draws
  unfocused** rather than blanking: the field re-reads on every keystroke, and typing `12` passes
  through `1`.
- **The three view controls re-enter `renderMakeTiledMma`** rather than calling `mtmRenderViz`.
  Redrawing six grids dominates the cost either way, and going through the full path means a toggle
  can never repaint from a state the last Render failed to replace.

**The rank warning does not apply here** and the tab deliberately does not call `updateRankWarning`.
`atom_layout_mnk` is *required* to be rank 3 and `permutation_mnk` is a rank-3 Tiler; neither is
drawn as a 2-D grid, so the warning would fire on every render and say nothing. `${id}-mtm-warning`
carries real diagnostics instead — an out-of-range warp id, and a coverage check asserting
every operand covers its whole tile (a hole would mean `mtmOperandGrid` dropped an out-of-range
offset and the picture is quietly incomplete). Both go through **one writer** at the end of
`mtmRenderViz`; `mtmReadHighlight` returns its message rather than writing it, because two functions
racing for one element is how a warning goes missing.

### make_tiled_copy_A / B / C

`tabs/make_tiled_copy_ab.js` bridges the MMA and Copy constructors. It takes any
offered MMA Op (warp MMA or WGMMA), `atom_layout_mnk`, `permutation_mnk`, operand A/B/C, and an existing
CopyAtom (SMEM→RMEM for A/B; see below for C). Copy dtype follows the operand's dtype (the accumulator's for C). No tensor layout or partitioning is involved.

`mcabComputeTiledCopy(mma, operand, atom)` uses the operand's TV layout as
`layout_tv_tiled` and its M×K / N×K tile as `Tiler_MN`, exactly like CuTe's constructors.
To derive each side it calls the shared `psdTile2ThrFrg` with a compact logical tile and
`right_inverse(atom.ref).compose(atom.src|dst)`. For ldmatrix the reference is DST;
for SIMT copies SRC, DST and reference agree. Both thread and value counts must be multiples
of the copy atom's counts. Every SRC/DST domain point is compared with CuTeDSL accessors,
including smaller atoms, expanded tiles, nontrivial permutations, reordered warps and K splits.

The comparison uses shared `copyPanes` inside a `.comp-viz-item.comp-viz-span`
wrapper. The `.comp-viz-item` class is required for shared fullscreen button discovery
on both panes. SRC is the row-address ownership map,
not physical SMEM offsets: lanes whose addresses ldmatrix ignores are omitted from that
picture, while the full aliased layout remains in the printed result and differential tests.
DST shows the receiving register slots and stays on the right in both comparisons. The Compare
segmented picker uses the same `.seg-control` styling as Cell labels and switches the left pane between SRC and the original MMA operand TV map. Shared pane
label IDs allow the titles to follow the comparison. Both panes reuse `mtmOperandGrid` and
`mtmBuildSVG`, including the thread/warp palette and focus masking. `mtmReadFocus`,
`mtmSyncFocusField`, and `mcaSyncLdsmControls` accept an optional tab prefix to share controls
without duplicating their behavior.

Badges follow `COPY_OP_MOVES`: SMEM for SRC and RMEM for DST. In MMA/COPY mode the left MMA pane names RMEM.

Operand C (`make_tiled_copy_C`) uses the accumulator's TV layout and M×N tile through the
same `mcabComputeTiledCopy` path. The offered Ops depend on the operand
(`MCAB_OPERAND_COPY_OPS`): A/B offer ldmatrix and the SIMT load `s2r`; C offers StMatrix and `r2s`
(epilogue stores, RMEM → SMEM) and `s2r` (loading a C source). `r2s`/`s2r` are CuTeDSL's
`CopyUniversalOp` presented in that direction, so their badges come from `COPY_OP_MOVES`.
For a StMatrix atom CuTe's reference layout is the register side (SRC), so `mcabCopyAtom` sets
`ref` and `values` from it and records `addrSide` for the ignored-lane filter.

**C's copy dtype.** A/B copy their operand's own type. C's CopyAtom may carry the epilogue's output
type (`mcabCopyDtype`), because kernels convert float accumulators before `stmatrix`; the TiledCopy
is in element coordinates, so only the atom's value count changes. The control defaults to "same as
the accumulator". In the URL it is an optional field after the Op-specific WGMMA tail
(`mcabURLCopyDtype`: index 14 for warp MMA, 19 for WGMMA), written only when set, so older URLs
parse unchanged; the shared TiledCopy editor reuses its Value dtype control for it. GPU validation
(`gpu_check.py --stmatrix`) fills each thread's accumulator fragment with element indices, retiles,
stmatrix-stores into SMEM (N-major, or M-major for `.trans`) and requires every element at its own
index; all 15 warp-MMA cases pass on GB200. An N permutation that interleaves columns is a valid
TiledCopy but needs SMEM laid out in the permuted order; with a plain tile CuTe refuses to compile
the copy for lack of 16 B alignment, which is a property of the SMEM tensor this tab does not model.
The Op picker is rebuilt by `mcabSyncCopyOptions` before any imported or preset value is
assigned, and the shared TiledCopy editor (`mtcSyncManualConstructor`) does the same after
writing the operand. A decoded `universal` CopyAtom becomes `r2s` for C and `s2r` for A/B.
In MMA/COPY the right pane is the copy's register side: DST for a load, SRC for the store.

C is refused when `atom_layout_mnk` replicates along both N and K. CuTe's `get_layoutC_TV`
lacks the stride-0 K step of its A/B siblings (the `tiled_mma` section pins this divergence),
and `make_tiled_copy_C` is built from it, so the CuTeDSL TiledCopy contradicts `partition_C`.
The `C_N_K_split_rejected` case pins both the divergence and the refusal. K replication with
N = 1 is drawn: the K warps hold the same accumulator coordinates and their stores overlap.
`unpack_bits` remains fixed to None. Source tensor contiguity/alignment and copying runtime values
are outside this tab. The view rejects element widths that split transpose units and produce
fewer than 32 destination lanes; this is a visualization limit, not a claim that CuTeDSL rejects
the CopyAtom. The MMA inputs are rank-3 constructor parameters rather than flattened tensors,
so this tab is exempt from the shared rank warning for the same reason as `make_tiled_mma`.

The Copy scope includes this tab after `make_tiled_copy_tv`; the internal feature name is `make_tiled_copy_ab`.
Its URL takes operand, MMA Op/ab/acc/K, atom layout, permutation, copy Op/matrix count/transpose/
bits, view, optional focus, and optional comparison (`src_dst` or `mma_copy`). Older URLs default to SRC/DST. Dynamic controls are rebuilt before imported values are assigned.
Each constructor section has a Decode from Pasteboard button followed by a default-collapsed
Manual construction section for its editable fields. The TiledMMA form uses shared
`mtmManualConstructorMarkup` and validated `mtmWriteConstructorControls`; the CopyAtom
form retains its shared dynamic copy controls. Constructor summaries remain visible
outside the folded controls. Decode reads a copied URL or query
through shared `parseKeyParam(search)`, rebuilds dependent options, and fills only that constructor.
Copy dtype must match the MMA operand; unsupported Copy Ops are rejected before changing inputs.
Clipboard denial falls back to a paste dialog for direct-file browsers.
Defaults, all presets, constructor imports, both modes, focus errors, invalid copy widths, both SVG hosts, comparison switching with an unchanged right pane, memory
badges and URL round trips are covered by DOM smoke tests. No new hardware Op is introduced.

### retile

`tabs/retile.js` ports `TiledCopy::retile` (`copy_atom.hpp:263–288`), not a generic reshape.
The direct inputs are the tiled TV layout, two-dimensional Tiler_MN, atom values per thread,
and the existing register tensor layout. These are precisely the layout parameters used by
retile; a CopyOp picker would add no information. `rtComputeRetile` builds the right inverse
of the tiled TV map over the tiler, upcasts by thread count × input mode-0 value count,
constructs the atom-sized value divider, zipped-divides the input, composes the value map,
and removes the leading singleton Rest coordinate. `rtUpcast` follows static layout upcast
including nested and zero strides. No new hardware operation is offered.

Retile needs right inverses of broadcast TV layouts. CuTe skips nonmatching strides while
scanning the sorted stride list, including stride-zero modes; the old pycute-style early
break in `right_inverse` incorrectly returned the empty inverse for those layouts. The shared
helper now continues scanning, retaining the original domain strides. A differential layout
case pins this behavior, and retile cases include broadcast across both warp dimensions.

The two RMEM panes share `mfragBuildValueSVG` with make_fragment, so scalar labels, logical
32-bit word packing, Rest colors, all later modes, zoom and fullscreen cannot diverge. Input
and result have identical scalar storage footprints. Each pane's colors identify that view's Rest groups;
regrouping therefore can change a value's color. Logical R# labels preserve storage identity
across both views, while outlines and coordinates describe the respective grouping.
The view rejects inputs that do not
cover complete retile groups. Counts name logical words, not compiler register allocation.

**Label toggles on fragment and gemm grids.** make_fragment, retile and gemm grids carry
domain labels that are always drawn (`T#V#`/`R#`, `desc +`, `TiledMMA`), so their value / index /
coord toggles are additive, as on partition_A/B/C, and may all be off (`mfragToggleMode`):
value adds `@`, the source offset (the partitioned tensor for make_fragment, the pane's own
layout for retile, the block's fragment offset for gemm); index adds the flat domain index (B
keeps `n + k*N` when transposed); coord adds the fragment coordinate. Default is all off.
No memory movement or physical SMEM addresses are shown. The copy algorithm's supported
value profile differs from an MMA value profile: CuTeDSL documents a V-mode rank limit of
two for `cute.copy`, whereas an MMA mode such as `(2,2,2)` has rank three. Compatible existing
copy groupings can work without retile; matching storage alone does not establish compatibility.

The retile and partition_S/D tabs share `mtcDecodeURL` for constructor decoding. Both retile sections decode clipboard URLs through shared `parsePastedKeyParam` and
`readPasteboardText` (also used by make_tiled_copy_A/B). TiledCopy imports accept primitive,
thread/value-derived and A/B constructors. Fragment imports evaluate `mfragCompute` on the
URL's partitioned input rather than mistaking that partition for its returned register layout.
Fixed-dtype Ops resolve `na` before computing. The thread label follows the fragment URL.
The `retile` feature key has six inputs: TV, tiler, atom values, dtype, RMEM layout, thread.

Rank warnings do not apply: the tiled TV is a constructor parameter with two modes, the tiler
is explicitly two-dimensional, and every register-tensor mode is enumerated by the shared
fragment view. The CuTeDSL oracle constructs each CopyAtom/TiledCopy and calls its actual
`retile` method, including x1/x2/x4, B gathering from other modes, FP8, column-order inputs,
SIMT, and later-stage modes. DOM tests cover defaults, presets, both import families, both
SVG hosts, invalid-input clearing, and URL round trips.

### partition_A / partition_B / partition_C

The input groups are `1. TiledMMA` (pasteboard decode, collapsed Manual construction
for the MMA Op, dtypes, shape, atom layout and permutation, plus constructor summary), `2. get_slice(thr_idx)`, and
`3. The tensor being partitioned`. The first group includes Decode from Pasteboard,
using shared clipboard/query parsing. `pabcImportTiledMma` validates the complete
constructor via `mtmDecodeConstructor` before updating controls, rebuilds dependent
options before assigning dtype/K values, normalizes an absent permutation, and
renders. Operand, thread, tensor, fragment selection, and visualization modes remain
partition-local. Invalid URLs leave the previous constructor untouched.
`mtmDecodeConstructor` lives with the TiledMMA math and is shared with gemm.

`tiled_mma.get_slice(t).partition_A(gA)` — the MMA twin of `partition_sd`, deliberately the **same
three levels with the same meanings**: a thread's work in one tile, that tile over the operand's
plane, that plane over the whole tensor. Read that section first; only what differs is below.

The result box below Render prints `pabcComputePartition`'s complete `partition` layout with the
active `partition_A`, `partition_B`, or `partition_C` name. A failed render clears the box.

**There is ONE implementation of `thrfrg_X`, not two.** `mtmThrfrg` in `make_tiled_mma.js` grew an
optional `tensorL` argument for this tab — `thrfrg_A` is *defined* over a tensor (`mma_atom.hpp:291`)
and make_tiled_mma only ever asks about one tile, so the tile was always the special case.
`mtmComputeTiledMma` likewise takes an optional `tensors` map. Grid 1 comes from a second call with
no tensor, which is what make_tiled_mma draws, rendered by `mtmOperandGrid` + `mtmBuildSVG` so the
two tabs cannot drift.

**The three grids are the RETURNED layout, split** — their blue headers are mode 0, modes 1-2 and
modes 3+ of `partition_X`'s result and concatenate back to it (`(2,2)` + `(8,2)` + `(4)` is
`((2,2),8,2,4)`). That is the invariant to preserve when touching this tab, and it is stronger than
partition_sd's (whose headers decompose `zipped_divide`, not the result).

**`permutation_mnk` folds into those Rest modes, so LEVEL 1 IS NOT THE TiledMMA's TILE.** A copy's
`Tiler_MN` gives one Rest entry per tile; an MMA's permutation does not, because the warp pattern can
repeat *inside* the permuted tile. Drawing the tile as level 1 was an actual bug, found from a shared
link:

```
B, atom_layout (2,2,1), permutation_mnk (32,32,16), tensor (128,32,4)
  tile is 32x16, but partition_B = ((2,2),8,2,4) — Rest 8x2, so a Rest position covers 16x16
  the grid said 4x2                                        ^ half the tile in N
```

Note that `partition_B` is byte-identical with and without that permutation — N's warp cover is
`8*2 = 16` and `perm N = 32` merely doubles it, so the repeat coalesces straight back into RestN.
A picture that changed when the result did not was wrong on its face.

**So the level-1 block is DERIVED, never assumed**: gather every `(thread, value)` cell at Rest 0 and
take the region they form, then compact the rows and columns it occupies. That is always what one
Rest position covers, for any permutation. The rows come back non-consecutive under a permuting
*layout* (32 rows spread over 48), which the header reports rather than hides — the block is still a
rectangle in its own coordinates, the same treatment `partition_sd` gives a strided tiler.

**The permutation stays visible in the two places it acts**: a plain multiple means the tile holds
several blocks, which grid 2's header names; a permuting layout also interleaves the rows (grid 1's
header) and makes Rest come back NESTED — `((2,32):(32,1),32,16)` on a (128,48) A gives
`((2,2,2),(2,2),3)`, Rest mode 0 being `(repeat inside the tile, blocks across the tensor)`. Grid 2
draws `size(RestX) x size(RestY)` and prints the nested layout in its header, so the nesting is
stated rather than flattened away silently.

`permutation_mnk` is still what `thrfrg_X` divides by, so it — not the block — is what must divide
the tensor; that check keeps using `tileMNK` and the error names it.

**Rank limits**: rank 2 to 4, same as `partition_sd` and for the same reason. There is no tiler-rank
question here — an MMA operand always spans exactly two axes, which `PABC_OPERAND` names per operand
(`A` → (M,K), `B` → (N,K), `C` → (M,N)) along with which `tile_size(M,N,K)` entries those are.

**No `updateRankWarning` call**, and for two reasons rather than one: `atom_layout_mnk` and
`permutation_mnk` are rank-3 by definition and are not drawn as grids (make_tiled_mma's reason), and
the tensor is fully drawn between grids 2 and 3 (partition_sd's reason). That leaves nothing the
warning could truthfully say.

**`make_fragment_A|B|C` has its own tab.** It accepts the exact layout returned by
`partition_A/B/C`, or receives a selected slice from that tab's make_fragment button. The button
re-renders the partition first, so an edited tensor field never hands off stale state.

The mode-selection field directly above the shortcut uses CuTe slice coordinates: `_` / `None`
keeps a mode, an integer selects an index, and nested tuples can slice nested Rest modes. Blank
keeps the first three modes and selects index zero in every later mode, matching the common
`tCsA[None,None,None,0]` stage selection before creating an RMEM fragment. An explicit `_` keeps
all modes. `pabcSelectFragment` validates tuple ranks, integer bounds, the complete atom-value
mode, and a resulting rank of at least three, then uses shared `slice_and_offset`. The preview
reports the sliced layout, scalar count, and source offset. The handoff passes only the sliced
layout: a source pointer's base offset does not change the new fragment's register layout.
Partition URLs have an optional tenth field for this selector; old nine-field URLs use auto.
CuTeDSL reference cases slice the source tensor before calling `make_fragment_A/B/C`, and record
both `slice_and_offset` and the resulting fragment to check A/B/C, stage indices, multiple later
modes, nested selectors, and default auto selection. DOM tests cover the shortcut, preview, URL
round trip, and invalid selections that must not navigate.

`mfragCompute` calls the
same `pabcMakeFragment` used by `pabcComputePartition`, checks that input mode 0 has the selected
warp MMA atom's value count, then enumerates every fragment coordinate. Each output scalar offset
is grouped into a 32-bit register word by dtype (two half/bfloat16 values or four FP8 values per
word). The drawing expands every Rest position from `partition_abc`'s level-2 grid into one
cell per atom value. It uses that grid's `colorHighlight(i + j * Rest0)` palette and `(i,j)`
coordinate, draws one outline around each expanded block, and labels scalar cells `T#V#`
with the logical register `R#` below. Register numbers repeat for values packed into the same
word. Rows flatten the atom value mode with the first Rest mode; columns flatten later Rest modes.
The partition layout does not encode a thread ID, so the tab has a thread-label field; the
partition tab passes its selected ID through the handoff, and old six-field URLs default to T0.
The labels describe mapping rather than runtime data or final physical register allocation.
CuTeDSL's direct `MmaAtom.make_fragment_A/B/C` output is the layout oracle; it
does not expose C++'s `ThrMMA::partition_fragment_A` wrapper. The register-word grouping follows
the output layout and dtype and is tested separately from the oracle layout.

The input rank is at least 3 by the API's own contract. `updateRankWarning` does not apply: every
mode is enumerated into scalar cells, with no flattening to an operand plane. WGMMA C and
register A are register fragments and use the same view. A WGMMA shared-memory A/B becomes a
descriptor tensor (see below), drawn one cell per descriptor. Blackwell TMEM fragments remain
outside this tab.

`tests/run.js` pins this tab the same indirect-but-complete way as `partition_sd` — every thread's
layout and base offset — plus `tile_mnk` and `thr_layout_vmnk`. The two permutation cases are the
section's point.

### partition_shape_A / partition_shape_B / partition_shape_C

`tiled_mma.partition_shape_X(shape)` returns a **Shape**: no thread, no tensor, no strides. The
tab's input groups are `1. TiledMMA` (the same pasteboard decode and folded Manual construction as
partition_A/B/C, via `mtmManualConstructorMarkup` / `mtmWriteConstructorControls`) and `2. The shape
being partitioned`. Decode keeps the operand and shape.

**The rule is CuTeDSL's, not C++'s.** C++ CuTe (`mma_atom.hpp:563-610`) partitions a dummy
compact layout and keeps its shape. CuTeDSL's op, the oracle, differs in two ways, and
`pshpComputeShape` implements CuTeDSL's version:

```
mode 0     the atom's per-thread value shape (mode 0 of any partition_X)
modes 1-2  shape_div(size(shape[i]), atom[i] * atom_layout[i])      permutation_mnk ignored
modes 3+   shape[3:], verbatim
```

- Rest is **flat**. With `((2,32):(32,1),32,16)` on a (128,48) A, `partition_A` gives
  `((2,2,2),(2,2),3)` and `partition_shape_A` gives `((2,2,2),4,3)`. A preset shows this.
- An extent **smaller** than one warp tile rounds up to 1. `partition_A` rejects that tensor,
  because its `zipped_divide` must be exact. The tab reports the rounding as a warning and still
  renders.
- An extent that is neither a multiple nor a divisor of its warp tile is CuTeDSL's
  "failed to partition ... with tiled_mma". The oracle records these as `expect_error` cases.

The shape field accepts a full layout, since C++ takes `shape(x)` of its argument, but warns
that the strides are dropped.

**Strides come from the consumer.** The result box also prints `make_fragment_X(shape)`:
`pabcMakeFragment` over `make_layout(shape)` (compact column-major, via `autoStride`), which matches
CuTeDSL's `TiledMma.make_fragment_X(shape)` and is checked against it. The **make_fragment**
button hands the shape string itself to make_fragment_A/B/C, whose parser reads it the same way.
It re-renders first, so an edited field never hands off a stale shape. Named variables register
the result as a Layout, `make_layout(shape)`, labelled "Shape (as make_layout)", because the
variables contract has no Shape type.

**Two grids, matching partition_A/B/C's first two.** The first is the unit the op steps across
the shape: one TiledMMA tile for the operand, computed without `permutation_mnk` (which this op
ignores) and therefore exactly the block one Rest position covers. It is drawn with each cell's
owning `T`/`V` from the shared `mtmOperandGrid` / `mtmTvLines`, the same ownership partition_A/B/C
and make_tiled_mma show; a WGMMA shared-memory operand is one uniform descriptor block. It used to
draw the whole input `make_layout(shape)` with tile outlines, which repeated grid 2 and did not
match partition_A/B/C. The input layout (`mtmCompactStride`, the dummy layout C++'s
`partition_shape` partitions, recorded by the oracle as `input`) is printed in its header instead.
The second is Rest modes 1-2 as `make_layout(Rest)`, column-major. Each cell adds the element
where its tile starts. Both use the shared value/index/coord labels and zoom, with separate mode sets
(`tileMode`, `mode`). Mode 0 is not drawn, since it is the same in every Rest cell, and modes 3+
are never tiled; the second header lists both, so it concatenates to the returned shape.

**No `updateRankWarning`.** The shape may have rank above 2, but neither grid flattens it. The
first draws one stated slice of modes 0-1 and prints the complete `make_layout(shape)` above it;
the second is always exactly Rest modes 1-2.

## Layout input convention (rank warnings)

The visualizer renders 2D grids, so any layout with outer rank > 2 (e.g. `(2,3,4):(1,2,6)`) renders value-correct but structurally-misleading. **Every tab that accepts layout-syntax input MUST surface this caveat** using the shared input component:

1. **HTML**: use `layoutInputField({ id, label, value, hint?, textarea?, rows?, placeholder? })` for every layout/shape input. Do NOT hand-roll `<input>`/`<textarea>` blocks for layout inputs.
2. **HTML (status)**: after the inputs, emit `statusDivs(prefix)` which renders the standard error + rank-warning pair (`${prefix}-error`, `${prefix}-warning`).
3. **JS (render)**: in the render function, call `updateRankWarning('${prefix}-warning', [[label1, val1], [label2, val2], ...])` with every layout input. It shows an amber note naming the offending fields when any has rank > 2.

Both helpers live in `ui.js` near `showErr`. Example:

```js
// HTML (inside generateYourTabContent):
${layoutInputField({ id: `${id}-mything-input`, label: 'My Layout', value: '(4,4):(1,4)' })}
${layoutInputField({ id: `${id}-mything-other`, label: 'Other', value: '' })}
${statusDivs(`${id}-mything`)}

// JS (inside renderMyThing):
const a = document.getElementById(`${tabId}-mything-input`).value;
const b = document.getElementById(`${tabId}-mything-other`).value;
updateRankWarning(`${tabId}-mything-warning`, [['My Layout', a], ['Other', b]]);
```

This is enforced by convention, not by the framework — if you add a new layout-input without these calls, the warning simply won't appear and the user won't know their rank-3 input is being flattened.

## Adding presets

**Every preset — and every tab's default input values — must render cleanly.** `addOuterTab` now
renders all 18 tabs on creation via `renderAllTabs`, so a tab whose defaults error would show its
error box before the user has touched anything.

**Every preset must render cleanly.** Presets are there to show working configurations, not to
demo error messages — never ship one that lands in the error box. If a case is worth teaching
because it is subtly wrong (e.g. a `val_layout` that can't vectorize), it belongs as a preset only
if the tab still renders and reports it as an inline diagnostic.

Edit the relevant `tabs/*.js` file and add preset buttons to its `generateXTabContent` output. Each preset button should call the tab's `setX(tabId, ...)` helper.

**For multi-line tiler presets, use `\\n` in the string** — the template literal then emits the two
characters `\n` into the attribute, and the onclick's own string literal reads them as a newline. A
single `\n` emits a *real* newline into the attribute, which is a SyntaxError inside a single-quoted
JS string: the browser reports it and the button silently does nothing. Two presets shipped that way.
`dom_smoke` now parses every inline handler and requires every preset button to have run, so this
cannot recur silently.


## Index (BASICS)

`tabs/index.js` implements tensor-view indexing through the existing `slice_and_offset`
port. `idxComputeIndex` is DOM-free: it parses an ordinary integer-strided layout
without the grid parser's rank padding, validates nested wildcard/integer coordinates,
and returns the exact sliced layout plus base offset. Scalar indices into hierarchical
modes use CuTe's linear indexing within that mode. Selecting every mode returns the
empty layout `():()` with one element and its base offset. `_` and `None` retain modes;
a wildcard for an entire hierarchical mode preserves that hierarchy, while nested
selectors follow CuTe's tuple concatenation rules.

The result text retains all modes and relative strides. Only the SVG is normalized to
a 2-D grid, with cells labeled by `base offset + relative offset`; the shared rank warning
explains flattening of the returned layout only. Input rank does not trigger a warning,
because the input is not drawn. No memory space is inferred. The `index` oracle section records
CuTeDSL's complete layout, every domain point, and offset. DOM tests cover defaults,
presets, oracle-derived result text, scalar rendering, error clearing, and URL round trips.


## gemm (MMA)

`tabs/gemm.js` visualizes `cute.gemm(tiled_mma, D, A, B, C)` coverage over already
partitioned RMEM fragments. The constructor has editable controls under a default-collapsed Manual construction
section, plus a read-only derived summary; `Decode from Pasteboard` accepts only `make_tiled_mma` URLs and
validates the whole constructor before committing it. A failed decode retains the
last valid constructor. A/B/C fragment inputs remain editable. D is disabled and
synchronized with C on edits and rendering; the UI always computes with D=C.
The pure computation retains separate-D support for the CuTeDSL differential corpus,
but legacy URL D overrides are normalized to C and new URLs export `same`.

`gemmCompute` is DOM-free and returns dispatch, M/N/K extents, TiledMMA traits, input
layouts, and scalar operand offsets for every logical (m,n,k) invocation. Dispatch
[4] and [5] apply to the existing warp MMA backend. Although algorithm.py documents
rank-one dispatch [1], the installed CuTeDSL IR verifier requires A/B rank 2 or 3;
the oracle pins this rejection. A single invocation uses (V,1) A/B and (V,1,1) C/D. The scalar dispatches [2]/[3]
are recognized and rejected with an implicit-V=1 explanation: no scalar FMA atom is
introduced by this tab. V sizes must match the imported atom; M/N/K extents must
agree. Calls are enumerated for coverage, not as a promise of instruction order.
Each C/D cell at a selected K represents all imported warps executing one atom
instruction each; A/B cells show the corresponding operand blocks.
The permutation changes matrix placement, not the explicit fragment repetition axes.

The A/B/C-D grids expose MK / NK / MN. The shared Alternative View reorders the
panes to the existing MMA quadrant arrangement and transposes B for display to KN.
All K repetitions are drawn; the K selector highlights the contributing A column
and B column (or row). Inactive K cells remain visible. V is one atom's register operands;
all semantic modes are accounted for. This is an exemption from generic rank>2
warnings, rather than a flattened layout visualization. Nested M/N/K modes use
CuTe linear indexing within that mode. The UI shows coverage only: no cell selection,
red selection boundary, or register-offset inspection. Per-invocation operand offsets
remain in the pure computation for differential verification. No new hardware Op is exposed.

`parseExactLayoutInput` in layout.js is shared with Index and avoids the grid
parser's rank padding. The gemm URL stores all six constructor fields, A/B/C/D
layouts (`same` for blank D), selected K, and an optional organization field
(`mk_nk_mn` / `mk_kn_mn`). Old 11-field URLs use the default organization. Import rebuilds the K selector before
assigning its value. SVG/fullscreen/export/text fitting reuse shared UI helpers.
Differential cases exercise the actual `cute.gemm` API during tracing and compare
every operand slice against CuTe tensor indexing, including K loops, nested modes,
separate D strides, other supported atom types, permuted warps, and K warp replication.
They do not assert compiler issue order or benchmark execution. DOM smoke covers
defaults, every preset, oracle result summaries and A/B/C cell counts, K highlighting,
B transpose and round-trip restoration, pasteboard decoding, failure preservation,
URL round trips (including legacy URLs), and errors. `gemmCoverageGrid` projects
the existing oracle invocation records into each operand grid; tests check all
operand blocks and the selected K contribution in both organizations. Shared
`.mma-group` / `.mma-alt` styles preserve the same SVG hosts and fullscreen controls.


The gemm view includes a static five-row dispatch reference with normalized forms.
`gemmHighlightDispatch` marks only the successfully validated `gemmCompute` dispatch,
using an Applied badge and `aria-current`; invalid inputs clear all applied markers.
The reference strikes through rule [1], which the warp backend rejects, and explains [4] as one K slice and [5] as an explicit K reduction. Rules [2]/[3] require scalar V=1, unlike the offered warp atoms. Highlight K is visible only for dispatch [3]/[5], including singleton explicit K; invalid inputs and [4] hide it and omit K-highlight wording. Transposing B changes only its display and preserves the active rule.
DOM checks drive all oracle cases, both dispatches, errors, and the alternative view.


`gemmFormatResult` reports the applied dispatch followed by three explicit M×K @
K×N = M×N shapes: per-cell TiledMMA dimensions in scalars, invocation-grid dimensions,
and final scalar dimensions. `gemmResultDimensions` uses atom MNK × warp replication
as the per-cell footprint, then multiplies componentwise by the fragment M/N/K repeats.
It does not multiply repeats by the larger permutation tile period, which would
count embedded repetitions twice (e.g. default N=16 per cell, not permutation N=32).
These are covered-element dimensions, not the bounding box of possibly permuted
coordinates. The oracle records base/final dimensions from the actual CuTeDSL atom
and thread layout; DOM tests check all three displayed products against those records.
The D field uses the shared layout input's `disabled` option and shows the current C
layout. A live C edit updates D immediately without changing the rendered result
until Render. Layout equality here is a UI simplification; CuTe itself permits
separate C/D layouts with compatible extents.


### Consistent input sections

Project preference: tabs with multiple input groups use the existing numbered,
initially open `<details class="cuo-section" open>` / `<summary>` /
`.cuo-section-body` pattern. Render/Export actions and overall result/status hosts
stay outside those sections. Do not replace this shared pattern with standalone
headings or custom panels. The gemm controls follow it with `1. TiledMMA` (pasteboard
decode and constructor summary) and `2. Per-thread fragments` (A/B/C and the
disabled D input). Both groups can collapse independently using native browser
behavior, with shared styling and unchanged input IDs.


Pasteboard decode buttons use the shared `.btn-decode` class, which adds 10px
of bottom margin before the following input or constructor summary. Keep this
spacing shared across tabs rather than adding per-button inline margins.


### Every MMA tab supports every MMA atom

Project rule: an MMA atom family offered anywhere is offered everywhere. `MMA_ALL_OPS`
(`make_mma_atom.js`) is the single registry. `mmaAtomEditorMarkup` always lists it and
always carries the WGMMA fields (hidden for warp Ops), `mmaSyncControls` treats every
prefix alike, and `mmaDecodeAtomInputs` / `mtmDecodeConstructor` accept both families for
every caller. `mmaDecodeAtomInputs` also records `atom.dtypes = {A, B, C}` (WGMMA's B may
differ from A), which consumers use instead of re-reading dtype controls. dom_smoke
fails if any MMA picker (mma, mtm, pabc, pshp, mfrag, gemm-mma, mcab, psd-manual-mma)
lists anything other than `MMA_ALL_OPS`. Adding an MMA atom therefore means, in one
change: its traits, its constructor fields, and correct behaviour plus CuTeDSL cases in
partition_A/B/C, partition_shape_A/B/C, make_fragment_A/B/C, gemm, make_tiled_copy_A/B
and the MMA-derived TiledCopy that partition_S/D and retile decode.

**URL tails.** Consumer URLs keep the six legacy TiledMMA fields (or four atom fields)
in their original positions and append the atom's Op-specific tail (WGMMA: `N, a_src,
a_major, b_major, b_dtype`) after the consumer's own optional fields:
partition_abc after the fragment selector, partition_shape_abc after the shape,
make_fragment_abc after the thread, gemm after the view, make_tiled_copy_ab after the
comparison. `mtmSplitConstructor` / `mtmJoinConstructor` (and `gemmConstructorFromURL`,
`mcabConstructorFromURL`, `mfragAtomInputsFromURL`) are the only places that know the
positions, so links exported before an Op family existed still parse.

**What WGMMA changes per consumer**, all pinned by the `warpgroup_*` oracle sections:

- *partition_A/B/C*: the shared `mtmThrfrg` derivation is unchanged. For a shared-memory
  A/B, mode 0 is the whole 64×K (N×K) atom block and every thread of a warpgroup gets it,
  so the level-1 grid visits one representative thread per atom (as `mtmOperandGrid`
  does) and draws a uniform descriptor block. Thread ids span 128 per warpgroup.
- *make_fragment_A/B/C* (`mmaMakeFragment`): RMEM operands use `pabcMakeFragment`.
  A shared-memory A/B becomes a descriptor tensor (`mmaDescriptorFragment`): mode 0
  collapses to `1:0` and every Rest stride is recast to 128-bit units as
  `ceil(stride / (128/bits))`, with Rest shapes divided by `ceil((128/bits) / stride)`.
  CuTeDSL 4.8 applies this without a divisibility check (a 3-element half_t stride
  becomes 1); the oracle pins that case. CuTeDSL requires an SMEM source tensor of the
  operand's real element type, which the generator supplies.
- *partition_shape_A/B/C*: the shape rule is unchanged, counted in warpgroup tiles.
  CuTeDSL rejects `make_fragment_X(shape)` for a descriptor operand (a descriptor needs
  a tensor), so the tab reports it unavailable and disables the handoff.
- *gemm*: a WGMMA shared-memory A/B argument is a descriptor tensor with V = 1
  (`(1,M,K)`); register A and C keep the atom's value count. CuTeDSL rejects a register
  tensor or a V ≠ 1 descriptor for a descriptor operand. Memory badges follow
  `atom[X].space`.
- *make_tiled_copy_A/B*: only an RMEM operand (WGMMA register A) has a destination
  fragment. For a descriptor operand CuTeDSL still builds a TiledCopy whose thread mode
  broadcasts the whole tile to all 128 threads of a warpgroup; `mcabComputeTiledCopy`
  rejects it with an explanation, and the oracle records the broadcast as the reason.
  **Show Warp Groups** is offered for WGMMA, as in make_tiled_mma.

The WGMMA Ops themselves passed `tests/gpu_check.py --warpgroup` on H100; these consumer
tabs add no new hardware Op. The consumer semantics are checked by tracing CuTeDSL in
the SM90a worker, not by execution.

### Editable TiledMMA fallback

The pasteboard-first TiledMMA sections in gemm, partition_A/B/C, and make_tiled_copy_A/B retain their
visible decode buttons and derived summaries. `mtmManualConstructorMarkup` supplies
a default-collapsed Manual construction section with the same Op/dtype/K
controls and layout fields used by the other MMA tabs. The MMAAtom fields are
flattened beside atom_layout_mnk/permutation_mnk (`mmaAtomEditorMarkup({nested:true})`)
with no inner decoder or inner fold: one decode path per constructor, the outer one.
`bare:true` drops the wrapper when an enclosing editor (partition_S/D's TiledCopy) already folds it. `mtmWriteConstructorControls`
validates a complete constructor before changing controls and rebuilds dependent
options before assigning values. Both imports and gemm presets/URL restores use it.
`mtmReadConstructorControls` supplies gemm rendering and export from current editable
fields, so cached decoded state cannot override a manual adjustment. Implied TF32
dtypes export as `na`. Changing Op rebuilds its legal options; changing textual
tiling fields takes effect on Render, and export reads them even before rendering.
The K-instruction field uses gemm-mma as its prefix, separate from gemm's highlighted
K-block selector. partition_ABC retains its public field IDs and its existing
render/read/export logic. Neither import nor rendering forces an expanded manual
section shut. DOM coverage checks initial folding, all imported constructor types,
manual edits affecting computation and exports, and failed decode preserving fields.


### Decode inputs always have an editable fallback

Project preference applies to every decoding input, including both retile inputs
(TiledCopy and RMEM fragment) and partition_S/D's TiledCopy. Keep Decode from
Pasteboard visible with `.btn-decode`, place the editable fields under a nested,
default-collapsed Manual construction section, and leave derived summaries outside.
Decode fills the same controls used for rendering and export. Constructor changes
must preserve dependent option ordering; invalid imports leave all controls intact.
The root AGENTS.md records this convention for future tabs.

Every Decode from Pasteboard handler goes through `decodeFromPasteboard` in `ui.js`,
passing its validating import function and `sources`: the `DECODE_SOURCE_TABS` keys
whose Export URL it accepts (`TILED_COPY_SOURCES` for TiledCopy consumers). A
rejected paste, including an empty pasteboard, writes the reason to the tab's
error box and opens one modal popup (`showDecodeFailurePopup`) that says the
input is invalid, repeats the reason, and names each source tab with an
**Open** button. Escape, Close or the backdrop dismiss it. A cancelled paste
prompt is not a failure. `tests/decode_popup.js` clicks every Decode button in
the real templates with rejected pastes; a new button must be added to its
`EXPECTED` map.

For retile this folds the existing fields; math and imports stay unchanged.
For partition_S/D, `mtcManualConstructorMarkup` offers primitive make_tiled_copy,
thread/value-derived make_tiled_copy_tv, and MMA-derived make_tiled_copy_A/B.
`mtcWriteManualConstructor` validates complete copy traits and MMA parameters before
changing controls. `mtcReadManualConstructor` generates the source constructor from
current fields; the existing `mtcDecodeURL` still supplies exact SRC/DST/reference
traits to the partition math. The form shares SIMT Op and dtype definitions,
TiledMMA controls, and the CopyAtom matrix/transpose synchronization with the
constructor tabs. No atom trait is inferred from an edited TV map.

The manual editor retains the imported source URL and a normalized field snapshot
in its dataset. An unchanged form preserves the original URL, including optional
view/focus tails; edited fields produce a canonical constructor URL. Render and
Export URL both read current fields. Presets and URL restore refill the editor.
This preserves legacy partition URLs while keeping manual edits shareable. DOM
coverage checks all constructor families against committed CuTeDSL cases, ldmatrix
SRC/DST after manual matrix-count changes, SIMT edits, rejected-import preservation,
retile edits, and export/import after editing.


### MMAAtom and CopyAtom inputs

Atom input groups are named MMAAtom and CopyAtom; the underlying hardware operation
remains an Op parameter, distinct from the constructed atom's type. These groups
now use the same decode-first pattern as TiledMMA/TiledCopy: a visible Decode from
Pasteboard button, default-folded Manual construction controls, and visible derived
summaries. This applies to make_mma_atom, make_tiled_mma, make_fragment_A/B/C,
make_copy_atom, make_tiled_copy, make_tiled_copy_tv, and atom inputs nested in the
manual TiledMMA/TiledCopy forms used by gemm, partition_A/B/C, make_tiled_copy_A/B,
and partition_S/D. A TMA atom is also a CopyAtom, with TMA-specific traits;
its atom input section is named CopyAtom (TMA), as in tma_partition. TMA operation
parameters remain identified as TMA operations.

`mmaAtomEditorMarkup` reuses the same Op/dtype/K controls and preserves existing
field IDs. `mmaDecodeAtomInputs` validates the supported Op/dtypes before updates;
`mmaImportAtom` imports only the atom, rebuilds dependent options, assigns values,
and invokes the owning render function. The owning status prefix is explicit for
nested editors, keeping decode errors in the enclosing tab's error host. TiledMMA
construction uses the same atom validation and places the atom fields (with
`nested:true`, so no decoder) directly above its atom-layout/permutation fields.

`mcaDecodeAtomURL` validates offered SIMT and ldmatrix atoms via the existing dtype
and LdMatrix trait tables. `mcaImportAtom` serves the standalone CopyAtom tab and
SIMT-only primitive/TV TiledCopy tabs; unsupported atoms are rejected before field
updates. A manual TiledCopy constructor (partition_S/D) flattens its CopyAtom fields
beside the other constructor parameters without a separate atom decoder; its
TiledCopy decoder is the import path. make_tiled_copy_A/B keeps its existing
CopyAtom import and shared dynamic matrix/transpose controls. No new hardware Op
is introduced. Legacy unpack_bits URL tails remain ignored as required by the
fixed-None convention. Constructor summaries stay outside the folded raw fields.

DOM smoke checks all atom editor headings and initial folding, real renders after
MMAAtom import in all consuming tabs, cross-Op dtype/K rebuilding, CopyAtom imports
into source/SIMT/MMA-derived consumers, rejected-import preservation, and the
partition_S layout against the existing ldmatrix CuTeDSL oracle. The existing
preset/default and shareable URL tests continue to exercise the unchanged fields.


`tma_partition` accepts `atom: CopyAtom` in CuTeDSL. Its first input section is
therefore titled `1. CopyAtom (TMA)`; the current partition math uses only the atom
element count and dtype. The TMA qualifier identifies the atom specialization.

## SMEM layout utilities (UTILITY)

`tabs/make_smem_layout.js` shares one parameterized template and DOM-free `smlCompute` between three tabs. The constructor follows the installed CuTeDSL `utils.hopper_helpers` API: A/B take layout enum, MMA tiler `(M,N,K)`, dtype and stage count; epilogue takes dtype, layout enum, `(M,N)` tile and epilogue stage count, with optional target shape and order. A/B static shape tuples may contain nested modes; Hopper epi tiles use scalar M/N extents. These are storage layouts, not TV ownership maps, allocations or transfers.

Selection chooses the largest 128B/64B/32B atom whose contiguous bit count divides the major dimension's bit count, falling back to the interleaved atom. The returned swizzle keeps exactly the parameters CuTeDSL returns, such as `Sw<3,4,3>` for every 128B atom. Those parameters are byte-based: kernels attach `layout.inner` to the SMEM pointer, and a pointer swizzle permutes byte addresses (the same fact `tmaSwizzleInfo` handles for TMA). `crd2idx` on the composed layout instead applies them to element offsets, which is not where data lands for elements wider than one byte. The grid therefore draws `smlElementSwizzle(sw, bits)`, the same swizzle with `M` lowered by log2(bytes per element) (`Sw<3,3,3>` for 16-bit types), and the result box names both forms. `tile_to_shape` is implemented with an appended atom and an ordered `blocked_product`; the CuTeDSL implementation rounds partial atoms up. The result prints the composed layout once; its swizzle and base shape/strides are already encoded there, so separate component lines are omitted. Inputs exceeding the visualization limits receive a diagnostic.

The stage control slices every outer mode after the first two at the chosen flattened remaining-mode index, adds the slice origin, then applies the element-unit swizzle to the full element offset. Stage shifts therefore cannot accidentally reset the swizzle phase. No returned modes are discarded: the complete layout is printed and higher modes are explicitly selectable, so the standard rank warning runs only on the displayed rank-two slice. A padded target gets a visible explanation. The shared value/index/coord label controls can be combined, with at least one selected, matching BASICS Layout. Value uses the full physical element offset including the stage origin; index is the column-major linear index of the displayed plane, and coord is its logical `(m,n)`. `smlState` keeps each helper’s label selection separate, and session snapshots restore the mode Sets through the shared preference validation.

Helper URLs encode `[architecture, LayoutEnum, tiler, dtype, stages]`, with optional `[smem_trg_shape, smem_order]` for epi. URL imports validate before assigning fields. Variables resolve these URLs through the same computation and store the composed result as **Swizzled Layout**; previews and clipboard copies retain both components. Session persistence captures all ordinary controls, including the selected stage.

Blackwell stays disabled, with computation and imports rejecting it. Its API is not interchangeable: A/B take a TiledMMA, derive partition shapes and major modes, and use `tile_to_mma_shape`; its epi helper lacks Hopper's target/order overrides. SM100 also has a special 128B atom for 32-bit M-major A / N-major B (`Swizzle<2,5,2>`). Enabling it will require distinct constructor controls and validation.

The `smem_layout` differential section checks shape/stride, size/cosize, swizzle parameters, and every `crd2idx` value of the composed layout against actual Hopper helper calls, then checks that the drawn element-unit swizzle equals the byte-address swizzle at every offset. DOM tests cover defaults, every preset, stage changes, disabled Blackwell, invalid-input cleanup, and URL round trips. Variable tests cover constructor-to-result extraction, raw composed text, types, previews, and visualization.

## domain_offset (Layout Operations)

`tabs/domain_offset.js` exposes CuTeDSL `cute.domain_offset(coord, tensor)`. `domainOffsetCompute` is DOM-free: parse a static affine or scaled-basis layout, normalize the coordinate, evaluate `crd2idx(coord, layout)`, and add it to the input iterator. The returned layout is unchanged. No tensor slicing, memory movement, cropping, or allocation-bounds checking occurs. Views can address beyond the original domain; negative coordinates are valid pointer/iterator arithmetic. Ordinary values are element offsets, not data values. Coordinate tensors use a flat tuple iterator and scaled-basis delta.

The input accepts an optional `iterator o layout` prefix. Scalar layouts use scalar iterators; basis layouts use one tuple component per output axis. Tensor variable results retain that prefix with type **Layout** and raw clipboard text. Raw prefixed tensors reopen in domain_offset with zero additional shift, preserving the result exactly; `variablesParseLayout` still extracts just the layout for layout-algebra consumers.

Nested coordinates match the shape structure. Flat coordinates are also allowed, including into nested modes: signed division truncates toward zero, and the final mode remains unbounded. The legacy JS `idx2crd` wraps dimensions and `crd2idx` uses floor division for negative flat coordinates, so this feature explicitly normalizes coordinates before calling the existing arithmetic helpers. It rejects `_`/None (slicing), malformed structures, unsafe integers, swizzled layouts, and mixed nonzero integer/scaled-basis strides that CuTeDSL cannot evaluate. A zero integer stride alongside basis strides is supported and oracle-tested.

The shared exact layout parser now has an opt-in `{basis:true}` argument; existing consumers retain integer-stride validation. CuTe `cosize` uses absolute strides; the differential reversed-stride case exposed and corrected the old last-point-based implementation in `Layout.cosize`.

Both original and shifted views use `layoutVisualization` / `renderLayoutVisualization` with independent label modes and shared zoom. Rank-one layouts are padded only for drawing. Higher outer modes are grouped into columns with the standard rank warning. The tab generator is appended to preserve existing disclosure indices in stored sessions. The feature stores `srcMode` and `dstMode` Sets through the existing validated session mechanism.

Domain-offset URLs opt into `FEATURE_SPEC.encodedInputs`: each input is encoded before joining the hyphen-separated key, and decoded after arity validation. This protects minus signs in offsets, origins, and strides without changing existing feature encodings. Failed imports validate before changing controls.

The `domain_offset` corpus uses actual `cute.make_tensor` and `cute.domain_offset` arithmetic/coordinate tensors as the oracle. It checks unchanged shape/stride/size/cosize, initial and shifted iterators, deltas, and every source and destination domain point. Cases cover row/column major, existing origins, broadcast and negative strides, negative/out-of-domain offsets, nested/flat coordinates, rank-one/rank-three shapes, and scaled-basis coordinate maps. DOM tests cover presets, full grids without cropping, labels, URL round trips, invalid-input cleanup, and preserved controls; variable and session tests retain iterator and label choices.


Domain-offset selections use the same shared red/blue palette and `layoutAxisLabelSVG` as Logical Divide. `renderLayoutVisualization` / `buildColoredLayoutSVG` accept an optional selection (row/column index Sets plus selected cell indices). An overlay path outlines each chosen element without changing its address color or adding extra grid cells. The coordinate-tensor path keeps output-coordinate labels, including distinct coord tags when modes are combined.

`domainOffsetCompute.selectedGrid` maps the normalized coordinate to the displayed row and flattened column. Each hierarchical coordinate leaf must be in range before that axis is highlighted; out-of-range coordinates never wrap or alias onto another logical cell. For valid selections, the original selected cell and returned `(0,0)` both point to the new iterator and are outlined. Valid axes can still be colored when the other axis is outside the displayed domain, with an explanatory warning. The oracle derives these indices from real CuTe identity tensors and compact layouts; tests cover nested/flattened coordinates, rank-three views, reversed/broadcast strides, and a nested out-of-range leaf whose flat index would otherwise alias a visible cell.


`domainOffsetColorMap` assigns the shared highlight palette to the unique addressed elements in the shifted view. Original cells receive the same color exactly when their addressed element appears in that map; other original cells are gray. Numeric tensors key by full element offset including the initial iterator, while coordinate tensors key by the entire output tuple, not just axis 0. Broadcast/aliased elements share colors. This is address correspondence, not memory-space or thread ownership coloring. The shared layout renderer's color callback accepts a scalar offset or full output-coordinate tuple. DOM tests compare every input/output cell color against the CuTeDSL oracle's before/after values across the full domain-offset corpus, including reversed strides, aliases, and coordinate tensors.

## left_inverse / right_inverse (Layout Operations)

`tabs/inverse.js` (prefix `inv`, URL feature `inverse`) has a `.seg-control` picker for
`left_inverse` / `right_inverse` and draws two panes in one column: `f` on top, the selected inverse
below. `invCompute` is DOM-free. It computes both inverses and evaluates both identities pointwise,
`L(f(j)) = j` over f's domain and `f(R(i)) = i` over R's domain, and keeps one warning list per
inverse. Only the selected inverse's warnings, summary and definition are shown. Neither CuTe
function reports a meaningless result, so that evaluation is the only diagnosis. Failing `j` for L
are outlined on f. With R selected, f's cells that R never returns are grayed. All findings are
**warnings**, never errors: f always renders, so every preset, including "no left inverse", stays a
valid preset. Presets keep the current picker. The URL carries it as an optional second input
(`inverse-<f>[-left|right]`), and the session stores it as the validated `inverseSide` preference.

**`left_inverse` follows CuTe C++ / CuTeDSL, not pycute.** pycute builds
`right_inverse(make_layout(f, complement(f)))`. CuTe instead sorts f's coalesced non-zero-stride
modes by stride `d_0 <= ... <= d_k` (a stable sort) and returns
`coalesce((d_0, d_1/d_0, ..., d_k/d_{k-1}, s_k) : (0, r_0, ..., r_k))`, where `r_i` is the mode's
domain stride. The two constructions agree on a bijection but differ elsewhere:

- `4:2` gives `(2,4):(0,1)` in CuTe and `(2,4):(4,1)` in pycute. They agree on f's image and differ off it.
- `(2,2):(3,1)` is injective with non-dividing extents. CuTe gives `(3,2):(2,1)`, while pycute's
  complement collapses and returns a wrong `2:2`.
- On non-injective inputs, pycute's complement can assert, while CuTe returns a layout.
- CuTeDSL raises "unable to compute the left inverse" for a negative stride or a sorted stride that
  does not divide the next. The port throws too, and the `expect_error` cases in `layout_ops` pin this.

A 437-layout random sweep against CuTeDSL matched both inverses exactly, including where it raises.
`make_tiled_mma` therefore spells out `mma_atom.hpp`'s own
`right_inverse(make_layout(vmnk, complement(vmnk)))` instead of calling `left_inverse`. Its input is a
bijection, so the result is unchanged, but the expression no longer relies on the two constructions
coinciding. `make_tmem_copy` keeps `left_inverse`, because `make_cotiled_copy` calls CuTe's.

`right_inverse` already matched CuTeDSL. It skips a non-matching stride with `continue` rather than
pycute's `break`, so stride-0 modes do not truncate it.

Every pane is drawn with mode 0 as rows and the remaining modes as columns, like domain_offset. The
cell index is therefore the layout's own domain index. The tab has no `<details>`, so inserting it
after Complement does not shift stored session disclosure indices. Inputs are URI-encoded in URLs
(`encodedInputs`) so negative strides survive the hyphen-separated key. The variables pasteboard
offers both inverses as **Layout** results, or only `right_inverse` when CuTe cannot form L.

## Composed Layout (BASICS)

`tabs/composed_layout.js` owns `clCompute`, a DOM-free evaluator for
`inner(offset + outer(coord))`. It preserves the base layout's exact logical
shape, evaluates every domain point in CuTe order, and keeps the three output
arrays separate from the DOM. The inner transformation is an ordinary Layout
or a Swizzle; the result is never presented as an ordinary shape/stride layout.
Scalar inputs use integer offsets, and scaled-basis bases use flat tuple offsets
with one entry per output axis. The latter require a Layout inner transformation;
mixed nonzero integer/basis strides and basis-output inner layouts are excluded.
Signed layout coordinates use the shared `domainOffsetCoordinate` normalization.
Swizzles reuse `parseSwizzleSpec` / `applySwizzleOffset` and reject intermediate
offsets outside [0, 2^31) rather than truncating through JS bit operations.

All three panes draw the same base domain through shared layout visualization
frames and SVG builders. The comparison slider sits above the grids with three stage labels (Original,
After Offset, After Inner Transformation). Its window spans two adjacent labels:
base/offset or offset/final (the default). A native two-position range input
provides dragging, clicking and arrow-key control; CSS animates the shared window
and honors reduced-motion preferences. Its accessible value names the active pair. All three frames stay laid out in a horizontal strip. A viewport clips it to
two panes; switching pairs translates the whole strip by one pane plus its gap,
in sync with the slider window. This preserves labels, zoom, and fullscreen
hosts and keeps the shared intermediate grid visible as it moves between sides.
The offscreen pane is inert and aria-hidden so its controls are not focusable.
Both transitions honor reduced-motion preferences. The optional fifth URL field stores this selection, and
older four-field links default to the final transformation. Session persistence
retains the slider as an ordinary range control. Only the base rank can flatten drawn modes, so only
that field receives a rank warning; the inner layout's domain is not drawn.
Values are mapping outputs, not tensor data. URL fields are individually encoded
to preserve signed offsets/strides, and session state retains per-pane labels.
Variable Table stores this compound type as **Composed Layout** with its
constructor URL and computes previews through `clCompute`.

The `composed_layout` differential section checks every base and final output
against CuTeDSL, including scalar and tuple offsets, nested modes, broadcasts,
identity and XOR swizzles, and layout-to-layout composition. CuTeDSL 4.8 constructs
the tuple-offset composed type but its MLIR `crd2idx` rejects evaluating it; that
case evaluates the constructed object's actual `outer`, `offset`, and `inner`
components using CuTeDSL calls. Scalar cases evaluate the composed object directly.
DOM tests drive defaults and every preset, all grids, type switching, labels,
zoom, warnings, stale-result cleanup, and production URL round trips. Variable
tests check previews and constructor preservation against the oracle.

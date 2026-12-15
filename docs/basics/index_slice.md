---
title: Index
parent: Basics
nav_order: 4
---

# Index

`cute.slice_and_offset(coord, layout)` is what indexing a tensor with `_` (`None`)
in some modes returns, as in `sA[(None, None, None, 0)]`. The result is the
remaining layout, plus the offset where the view starts. Use this tab to see which
elements of the original tensor a slice addresses, such as one stage of a
pipelined buffer.

## What you see

The result box prints the **Returned layout** with its relative strides, the
**Base offset**, and the number of **Elements**. The grid draws only the
returned layout. Rows are its mode 0, and columns are all remaining modes,
flattened column-major. Each cell shows `base offset + relative offset`, which is the
element's offset in the *original* tensor. Colors repeat every 8 offsets. See
[Reading a layout grid](../index.md#reading-a-layout-grid) for the
**value / index / coord** toggles.

`_` and `None` keep a mode. A zero-based integer fixes it. The index must match
the layout's mode structure, and an integer for a whole nested mode indexes it
column-major.

## Example: one pipeline stage

`((2,2,2),4,2,4):((1,256,8),1024,16,4096)` indexed with `(_, _, _, 0)` [Open ↗](../../?key=index-%28%282%2C2%2C2%29%2C4%2C2%2C4%29%3A%28%281%2C256%2C8%29%2C1024%2C16%2C4096%29-%28_%2C+_%2C+_%2C+0%29)

The last mode is 4 stages, 4096 elements apart. The result is
`((2,2,2),4,2):((1,256,8),1024,16)` with base offset 0 and 64 elements, drawn
8×8. Column 0 reads `0, 1, 256, 257, 8, 9, 264, 265` down the rows (mode 0's
three sub-modes), and row 0 reads `0, 1024, 2048, 3072, 16, 1040, 2064, 3088`.
The amber note appears because the returned layout has rank 3. The numbers are
exact; only the columns combine modes 1 and 2.

With `(_, _, _, 2)` [Open ↗](../../?key=index-%28%282%2C2%2C2%29%2C4%2C2%2C4%29%3A%28%281%2C256%2C8%29%2C1024%2C16%2C4096%29-%28_%2C+_%2C+_%2C+2%29),
the returned layout is the same, but the base offset is `8192 = 2·4096` and every
cell grows by 8192. Cell `(0,0)` shows 8192.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=index-%28%282%2C2%2C2%29%2C4%2C2%2C4%29%3A%28%281%2C256%2C8%29%2C1024%2C16%2C4096%29-%28_%2C+_%2C+_%2C+0%29&amp;embed=1" data-label="(_, _, _, 0)" title="Live example: Index" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=index-%28%282%2C2%2C2%29%2C4%2C2%2C4%29%3A%28%281%2C256%2C8%29%2C1024%2C16%2C4096%29-%28_%2C+_%2C+_%2C+2%29&amp;embed=1" data-label="(_, _, _, 2)" title="Live example: Index" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: indexing inside a nested mode

`((2,3),4):((1,8),2)` indexed with `((_,1),_)` [Open ↗](../../?key=index-%28%282%2C3%29%2C4%29%3A%28%281%2C8%29%2C2%29-%28%28_%2C1%29%2C_%29)

This keeps the inner `2` of mode 0, fixes its `3` sub-mode at 1, and keeps
mode 1. The result is `(2,4):(1,2)` with base offset `8` (1 × stride 8). The 2×4
grid reads `8 10 12 14` on row 0 and `9 11 13 15` on row 1.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=index-%28%282%2C3%29%2C4%29%3A%28%281%2C8%29%2C2%29-%28%28_%2C1%29%2C_%29&amp;embed=1" title="Live example: Index" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A rank-1 result is drawn as one column. `(4,8):(8,1)` with `(2,_)`
  [Open ↗](../../?key=index-%284%2C8%29%3A%288%2C1%29-%282%2C_%29)
  returns row 2 as `(8):(1)` with base offset 16, drawn as 8 rows holding 16–23.
- Indexing every mode returns the empty layout `():()` with one element.
  The base offset is then that element's offset.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=index-%284%2C8%29%3A%288%2C1%29-%282%2C_%29&amp;embed=1" title="Live example: Index" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

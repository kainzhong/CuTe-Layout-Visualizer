---
title: Zipped / Tiled / Flat Product
parent: Layout Operations
nav_order: 8
---

# Zipped / Tiled / Flat Product

`cute.zipped_product`, `cute.tiled_product` and `cute.flat_product`: the
[Logical Product](logical_product.md) of a block `A` and a single-layout tiler
`B`, with the result's modes regrouped. Use it to see which shape CuTe hands back
from each variant.

## What you see

The three grids are **A** (one color), the **Tiler** (plain gray), and the
**Result**. The result grid has `size(A)` rows and `size(B)` columns: each column
is one copy of A, flattened column-major down the rows, and column `n` has color
`n`, so column 0 matches A. Cells show offsets as in any
[layout grid](../index.md#reading-a-layout-grid).

All three variants contain the same cells at the same positions, so the picture
never changes. The **Variant** menu only changes the text in the result box and
the result title:

- `zipped_product`: rank 2, `(A, rest)`, where `rest` indexes the copies.
- `tiled_product`: `rest` unpacked one level, rank `1 + rank(rest)`.
- `flat_product`: every mode at the top level.

## Example: a row-major block, six copies

`(4,3):(3,1)`, tiler `(2,3):(1,2)` [Open ↗](../../?key=zipped_product-%284%2C3%29%3A%283%2C1%29-%282%2C3%29%3A%281%2C2%29)

The result is a 12×6 grid. Column 0 is A read column-major, 0, 3, 6, 9, 1, 4, ...,
11, and column `n` is the same block shifted by `12n`. The variants print:

| Variant | Result |
| --- | --- |
| `zipped_product` | `((4,3),(2,3)):((3,1),(12,24))` |
| `tiled_product` | `((4,3),2,3):((3,1),12,24)` |
| `flat_product` | `(4,3,2,3):(3,1,12,24)` |

The tiler's `(2,3)` survives as the trailing modes `2:12` and `3:24`: step one
copy down the tiler's first mode to add 12, one along its second to add 24.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=zipped_product-%284%2C3%29%3A%283%2C1%29-%282%2C3%29%3A%281%2C2%29&amp;embed=1" title="Live example: Zipped / Tiled / Flat Product" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- This tab takes one tiler layout only. For a tiler with one layout per mode, use
  [Logical Product](logical_product.md).
- The palette has 8 colors, so column 8 reuses column 0's color.

---
title: Blocked Product
parent: Layout Operations
nav_order: 9
---

# Blocked Product

`cute.blocked_product(A, tiler)`: lay copies of a block `A` side by side as
contiguous sub-blocks of a bigger matrix, one copy per tiler point. Use it to
build a tile from a per-thread block and a thread layout; `tile_to_shape` is
built on it.

## What you see

The three grids are **A** (one color), the **Tiler** (plain gray), and the
**Result**. Unlike [Logical Product](logical_product.md), A and the tiler are
paired mode by mode (padded to a common rank): result mode `i` is
`(A_i, tiler_i)`, so the grid has `size(A_0)·size(tiler_0)` rows and
`size(A_1)·size(tiler_1)` columns.

Cells show offsets as in any [layout grid](../index.md#reading-a-layout-grid).
The color says which copy of A a cell belongs to: the copy at block position
`(t0, t1)` has color `t0 + t1·size(tiler_0)`, so the top-left block matches A.
Each copy is one solid rectangle of A's shape.

## Example: 2×2 blocks on a 3×3 tiler

`(2,2):(1,2)`, tiler `(3,3):(1,3)` [Open ↗](../../?key=blocked_product-%282%2C2%29%3A%281%2C2%29-%283%2C3%29%3A%281%2C3%29)

The result `((2,3),(2,3)):((1,4),(2,12))` is a 6×6 grid of nine 2×2 blocks.
Block `k` holds offsets `4k` to `4k+3`, laid out like A. The tiler is
column-major, so the copies run down first: the block below A (rows 2–3,
columns 0–1) holds 4–7, and the block to its right (rows 0–1, columns 2–3)
holds 12–15.

Open [Raked Product](raked_product.md) with the same inputs to see the same nine
copies scattered across the grid instead of clumped.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=blocked_product-%282%2C2%29%3A%281%2C2%29-%283%2C3%29%3A%281%2C3%29&amp;embed=1" title="Live example: Blocked Product" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- The palette has 8 colors, so in this example block 8 (bottom-right) reuses
  A's color.

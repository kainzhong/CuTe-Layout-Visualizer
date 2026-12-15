---
title: Raked Product
parent: Layout Operations
nav_order: 10
---

# Raked Product

`cute.raked_product(A, tiler)`: reproduce a block `A` across a tiler like
[Blocked Product](blocked_product.md), but interleave the copies so each one is
spread across the whole tile. Thread–value layouts are built this way, giving
each thread values spread over the tile rather than one contiguous chunk.

## What you see

The three grids are **A** (one color), the **Tiler** (plain gray), and the
**Result**. The result has the same shape as Blocked Product's, but mode `i`
becomes `(tiler_i, A_i)`: the tiler index changes fastest along each axis.

Cells show offsets as in any [layout grid](../index.md#reading-a-layout-grid).
The color says which copy of A a cell belongs to, numbered as in Blocked Product
(`t0 + t1·size(tiler_0)`). Cells of one color sit `size(tiler_i)` apart along
axis `i`, and the top-left cell belongs to the copy that matches A.

## Example: 2×2 blocks on a 3×3 tiler

`(2,2):(1,2)`, tiler `(3,3):(1,3)` [Open ↗](../../?key=raked_product-%282%2C2%29%3A%281%2C2%29-%283%2C3%29%3A%281%2C3%29)

These are the inputs of the [Blocked Product example](blocked_product.md).
The result `((3,2),(3,2)):((4,1),(12,2))` is again 6×6 with nine copies, and
copy `k` again holds offsets `4k` to `4k+3`. Only the positions change. The copy
holding 0–3 sits at cells `(0,0)`, `(3,0)`, `(0,3)` and `(3,3)`, three apart in
each direction. Row 0 reads 0, 12, 24, 2, 14, 26: one cell from each of three
copies, then the next cell of each.

Compare the two pages' result grids: same colors, same counts, clumped there and
scattered here.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=raked_product-%282%2C2%29%3A%281%2C2%29-%283%2C3%29%3A%281%2C3%29&amp;embed=1" title="Live example: Raked Product" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- The palette has 8 colors, so copy 8 reuses A's color.

---
title: Logical Product
parent: Layout Operations
nav_order: 7
---

# Logical Product

`cute.logical_product(A, tiler)`: reproduce a block layout `A` once for every
point of a tiler. It is the dual of [Logical Divide](logical_divide.md): divide
cuts a big layout into tiles, product builds a big layout out of copies of a tile.

## What you see

Three grids, top to bottom:

- **A**: the block, drawn as an ordinary layout grid, all in one color (color 0).
- **Tiler**: the tiler as a plain gray layout. A multi-line tiler draws one small
  grid per line, labeled `Tiler[0]`, `Tiler[1]`, ...
- **Result**: the product. Cells show offsets as in any
  [layout grid](../index.md#reading-a-layout-grid); the color says which copy of
  A the cell belongs to. The copy at the origin keeps A's color 0, and each
  further copy takes the next color.

The result box above the buttons prints `logical_product(A, tiler) = ...` in CuTe
syntax.

How the copies are arranged depends on the tiler:

- **One layout** `B`: the result is `(A, complement(A, size(A)·cosize(B)) ∘ B)`.
  Rows are A, flattened into a single column of `size(A)` cells, and each column
  is one copy, so column `n` has color `n`. The tiler indexes the offsets A
  leaves free (its complement), so for a compact A a tiler stride of 1 means
  the next whole copy.
- **One line per mode** (`<B0, B1>`): mode `i` of A is reproduced by line `i`, so
  A stays a 2-D block and the copies tile the grid as blocks. Block `(t0, t1)` has
  color `t0 + t1 * size(B0)`.

## Example: one copy per column

| `(5,3):(1,5)`, tiler `(2,2):(1,2)` [Open ↗](../../?key=logical_product-%285%2C3%29%3A%281%2C5%29-%282%2C2%29%3A%281%2C2%29) | `(2,2):(1,2)`, tiler `3:2` [Open ↗](../../?key=logical_product-%282%2C2%29%3A%281%2C2%29-3%3A2) |
| --- | --- |
| A 15×4 grid; columns start at 0, 15, 30, 45. | A 4×3 grid; columns start at 0, 8, 16. |

On the left, the 5×3 block is flattened into the 15 rows of each column, and the
four copies sit back to back: result `((5,3),(2,2)):((1,5),(15,30))`. On the
right, the tiler's stride 2 skips every other copy-sized slot, so offsets 4–7 and
12–15 are never used.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=logical_product-%285%2C3%29%3A%281%2C5%29-%282%2C2%29%3A%281%2C2%29&amp;embed=1" data-label="(5,3):(1,5), tiler (2,2):(1,2)" title="Live example: Logical Product: (5,3):(1,5), tiler (2,2):(1,2)" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=logical_product-%282%2C2%29%3A%281%2C2%29-3%3A2&amp;embed=1" data-label="(2,2):(1,2), tiler 3:2" title="Live example: Logical Product: (2,2):(1,2), tiler 3:2" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a tiler per mode

`(4,3):(3,1)` with tiler lines `2:1` and `3:1` [Open ↗](../../?key=logical_product-%284%2C3%29%3A%283%2C1%29-2%3A1%0A3%3A1)

The result `((4,2),(3,3)):((3,1),(1,3))` is an 8×9 grid of six 4×3 blocks. The
top-left block is A (offsets 0–11, row-major). The block below starts at 1 and the
block to its right starts at 3. Each mode is reproduced on its own: mode 0 of A,
`4:3`, puts its second copy at 1, the first offset it leaves free; mode 1, `3:1`,
puts its copies at 0, 3 and 6. So offsets repeat across blocks: cell `(0,3)` shows
3, as does A's cell `(1,0)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=logical_product-%284%2C3%29%3A%283%2C1%29-2%3A1%0A3%3A1&amp;embed=1" title="Live example: Logical Product" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A by-mode tiler reproduces each mode independently, so copies can overlap. For
  a non-overlapping 2-D tiling, use [Blocked Product](blocked_product.md) or
  [Raked Product](raked_product.md).
- The palette has 8 colors, so copy 8 reuses copy 0's color.

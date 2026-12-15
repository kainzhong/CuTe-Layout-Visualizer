---
title: Complement
parent: Layout Operations
nav_order: 2
---

# Complement

`cute.complement(L, cotarget)`: the layout of offsets that `L` leaves free.
Shifting L by every output of its complement covers `[0, size(cotarget))`. This
is the "rest" that [Logical Divide](logical_divide.md) and
[Logical Product](logical_product.md) are built on.

## What you see

Three grids, top to bottom:

- **Cotarget with L tiled by complement**: the cotarget's grid, one cell per
  offset. Each cell's offset is placed where the cotarget layout puts it. Cells L
  produces are in full color with a dark border. Every copy of L shifted by a
  non-zero output of the complement is drawn faded in the color of the L cell
  it copies. A gray cell is reached by neither.
- **L**: the input as a plain [layout grid](../index.md#reading-a-layout-grid).
- **Complement**: the result as a plain layout grid. Its values are the shifts.
  Value 0 is L itself.

The result box prints `complement(L, N) = ...`, where `N = size(cotarget)`.
Only the cotarget's size enters the math. Its stride only changes where each
offset is drawn: enter `(4,4)` or `(4,4):(1,4)` for column-major,
`(4,4):(4,1)` for row-major.

## Example: a 2×2 block in a row-major 4×4

`L = (2,2):(4,1)`, cotarget `(4,4):(4,1)` [Open ↗](../../?key=complement-%282%2C2%29%3A%284%2C1%29-%284%2C4%29%3A%284%2C1%29)

L produces offsets 0, 1, 4, 5: the top-left 2×2 block, in full color. The
complement is `(2,2):(2,8)`, with values 0, 2, 8, 10. The three non-zero shifts
place faded copies of the block at the top-right, bottom-left and bottom-right.
Cell `(0,2)` holds offset 2 = 0 + 2 and is drawn in the color of offset 0's cell.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=complement-%282%2C2%29%3A%284%2C1%29-%284%2C4%29%3A%284%2C1%29&amp;embed=1" title="Live example: Complement" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: interleaving

`L = (4):(2)`, cotarget `(8):(1)` [Open ↗](../../?key=complement-%284%29%3A%282%29-%288%29%3A%281%29)

L takes the even offsets 0, 2, 4, 6. The complement `2:1` has one non-zero
shift, 1, so a faded copy fills the odd offsets. Each odd cell is faded in the
color of the even cell above it.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=complement-%284%29%3A%282%29-%288%29%3A%281%29&amp;embed=1" title="Live example: Complement" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Every output of L must lie in `[0, size(cotarget))`. Otherwise the tab reports
  an error.
- L must use ordinary integer strides. CuTe does not define `complement` for
  coordinate (basis-strided) layouts.

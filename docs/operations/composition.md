---
title: Composition
parent: Layout Operations
nav_order: 1
---

# Composition

`cute.composition(A, B)`: the layout `R(c) = A(B(c))`. Use it to see which
elements of `A` a tile or tiler `B` picks out, and in what order `R` visits them.

## What you see

Four grids:

- **A** and **B**: the inputs as plain [layout grids](../index.md#reading-a-layout-grid).
  A tiler with one layout per line draws `B[0]` and `B[1]` stacked.
- **A highlighted by B**: A again, with the cells B points at in color and the
  rest gray. B's outputs are A's 1-D coordinates, not A's offsets: B's value `k`
  lights the cell whose **index** label in A is `k`.
- **R = A(B)**: drawn on B's grid. Each cell holds the offset of the A cell it
  picked.

In the last two grids the color is keyed by the offset, so a cell of R has the
same color as its source cell in A. The result box prints the composition in
CuTe syntax, `R = A(B) = ...`.

With a tiler (one layout per line), line 0 acts on A's mode 0 and line 1 on
mode 1. `B[0]` picks rows, `B[1]` picks columns, and R is a
`size(B[0])`×`size(B[1])` grid.

**Render complement** adds a fourth grid with `complement(R, size(A))` and
marks it on the highlighted A. Cells whose offset is an output of the complement
get an amber outline, and the shifted copies of R's tile that the complement
places are drawn faded in the color of the cell they copy.

## Example: a 1-D tile of a row-major A

`A = (4,4):(4,1)`, `B = (2,2):(1,2)` [Open ↗](../../?key=composition-%284%2C4%29%3A%284%2C1%29-%282%2C2%29%3A%281%2C2%29)

B's outputs are 0–3, which are A's indices 0–3: the first column of A, holding
offsets 0, 4, 8, 12. Those four cells light up. R arranges them in B's 2×2 shape,
so `R(1,0) = 4` and `R(0,1) = 8`, and the result is `(2,2):(4,8)`. Note that B
selected a *column* of A even though its values are consecutive: the order is
A's column-major indexing, not A's row-major offsets.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=composition-%284%2C4%29%3A%284%2C1%29-%282%2C2%29%3A%281%2C2%29&amp;embed=1" title="Live example: Composition" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a tiler per mode

`A = (12,(4,8)):(59,(13,1))` with tiler lines `(3):(4)` and `(8):(2)`
[Open ↗](../../?key=composition-%2812%2C%284%2C8%29%29%3A%2859%2C%2813%2C1%29%29-%283%29%3A%284%29%0A%288%29%3A%282%29)

`3:4` keeps rows 0, 4, 8 and `8:2` keeps the even columns 0–14, so 24 scattered
cells of the 12×32 grid light up. R packs them into a 3×8 grid: row 1 starts at
236, which is A's cell `(4,0)`, and `R(0,1) = 26` is A's cell `(0,2)`. The result
box reads `R = A(Tiler) = (3,(2,4)):(236,(26,1))`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=composition-%2812%2C%284%2C8%29%29%3A%2859%2C%2813%2C1%29%29-%283%29%3A%284%29%0A%288%29%3A%282%29&amp;embed=1" title="Live example: Composition" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Every value of B must be a valid index into A (`< size(A)`). Otherwise the tab
  reports an error.
- The color palette has 8 colors keyed by offset, so offsets 0 and 8 share a color.
- A can be a coordinate (basis-strided) layout. R's cells then show
  coordinates, and **Render complement** is disabled, since CuTe does not define
  `complement` for such layouts.

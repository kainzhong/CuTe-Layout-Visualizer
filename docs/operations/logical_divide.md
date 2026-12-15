---
title: Logical Divide
parent: Layout Operations
nav_order: 4
---

# Logical Divide

`cute.logical_divide(A, tiler)`: split A into tiles of the tiler's shape. Use it
to see which elements of A form a tile, including when the tiler is strided and
a tile is scattered across A.

## What you see

Three grids, top to bottom:

- **A**: every cell is colored by the tile it belongs to. Same color means same
  tile. A gray cell belongs to no tile.
- **Tiler**: the tiler as a plain layout, with its text in the accent color used
  to mark it on A.
- **Result**: the divided layout, colored the same way. Each cell keeps its
  offset, so you can find it in A by value.

The result box prints `logical_divide(A, tiler) = ...`. Tile colors come from an
8-color palette, so with more than 8 tiles the colors repeat.

The tiler takes one of two forms, and the marking differs:

- **One layout `B`**: B's values are A's 1-D coordinates (the **index** label),
  so a tile is a set of index positions. The first tile is outlined in red on
  A. In the result, rows are positions within a tile and **each column is one
  tile**.
- **One layout per line** (`<B0, B1>`): line 0 divides A's rows and line 1 its
  columns. On A, the row labels `B0` selects are bold red and the column labels
  `B1` selects are bold blue. The first tile is where they cross. In the
  result, each tile is a contiguous `size(B0)`×`size(B1)` block.

## Example: one layout

`A = (4,4):(1,4)`, tiler `(2,2):(1,4)` [Open ↗](../../?key=logical_divide-%284%2C4%29%3A%281%2C4%29-%282%2C2%29%3A%281%2C4%29)

The tiler's values 0, 1, 4, 5 pick A's top-left 2×2 block, outlined in red. The
other three 2×2 blocks are the other tiles. The result
`((2,2),(2,2)):((1,4),(2,8))` puts each tile in one column: column 0 holds 0, 1,
4, 5, and column 1 holds the block below it, 2, 3, 6, 7.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=logical_divide-%284%2C4%29%3A%281%2C4%29-%282%2C2%29%3A%281%2C4%29&amp;embed=1" title="Live example: Logical Divide" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a tiler per mode

`A = (8,8):(8,1)` with tiler lines `2:4` and `4:2` [Open ↗](../../?key=logical_divide-%288%2C8%29%3A%288%2C1%29-2%3A4%0A4%3A2)

`2:4` selects rows 0 and 4 (red labels) and `4:2` selects columns 0, 2, 4, 6
(blue labels), so the first tile is 8 cells scattered over A. The 8 tiles get
8 distinct colors. In the result `((2,4),(4,2)):((32,8),(2,1))` the first
tile is gathered into the top-left 2×4 block: 0, 2, 4, 6 over 32, 34, 36, 38.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=logical_divide-%288%2C8%29%3A%288%2C1%29-2%3A4%0A4%3A2&amp;embed=1" title="Live example: Logical Divide" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A one-layout tiler indexes A in column-major order regardless of A's strides.
  Use the **index** toggle on A to read which cells it means.
- A can be a coordinate (basis-strided) layout. The tiler must use ordinary
  strides.
- [Zipped / Tiled / Flat Divide](zipped_divide.md) draws the same tiles with the
  result regrouped so every tile is one column.

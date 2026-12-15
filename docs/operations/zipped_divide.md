---
title: Zipped / Tiled / Flat Divide
parent: Layout Operations
nav_order: 5
---

# Zipped / Tiled / Flat Divide

`cute.zipped_divide(A, tiler)`, `cute.tiled_divide` and `cute.flat_divide`: the
same split as [Logical Divide](logical_divide.md), regrouped so that all
tile-local modes come first and all "which tile" modes come after. This is the
shape partitioning code usually wants: index the tile, then the element in it.

## What you see

The **A** and **Tiler** grids, their colors, and the red/blue marks match
[Logical Divide](logical_divide.md#what-you-see): each cell of A is colored by its
tile.

The **Result** grid always draws `zipped_divide`'s rank-2 form,
`((tile modes...), (rest modes...))`:

- **Rows** are the position within a tile (mode 0).
- **Columns** are which tile (mode 1). Every column is one whole tile, in one
  color.

The **Variant** picker changes only the text in the result box and the result
title. The three functions return the same cells at the same positions and
differ only in how the modes are grouped:

| Variant | Grouping |
| --- | --- |
| `zipped_divide` | `((tile...), (rest...))` |
| `tiled_divide` | `((tile...), rest0, rest1, ...)` |
| `flat_divide` | `(tile0, tile1, ..., rest0, rest1, ...)` |

## Example: a tiler per mode

`A = (8,8):(8,1)` with tiler lines `2:4` and `4:2` [Open ↗](../../?key=zipped_divide-%288%2C8%29%3A%288%2C1%29-2%3A4%0A4%3A2)

The tiler picks rows 0, 4 and columns 0, 2, 4, 6 for the first tile, as in the
Logical Divide example. The result is an 8×8 grid of 8 tiles, one per column.
Column 0 lists the first tile, 0, 32, 2, 34, 4, 36, 6, 38, in tile-local
column-major order. Column 1 is the tile one row down in A, starting at 8, 40.
The picker prints:

- `zipped_divide`: `((2,4),(4,2)):((32,2),(8,1))`
- `tiled_divide`: `((2,4),4,2):((32,2),8,1)`
- `flat_divide`: `(2,4,4,2):(32,2,8,1)`

Compare with `logical_divide`'s `((2,4),(4,2)):((32,8),(2,1))`, which keeps each
axis's tile and rest together instead.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=zipped_divide-%288%2C8%29%3A%288%2C1%29-2%3A4%0A4%3A2&amp;embed=1" title="Live example: Zipped / Tiled / Flat Divide" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- With a single-layout tiler, `zipped_divide` equals `logical_divide`, so the
  picture matches the Logical Divide tab exactly.
- The Variant choice is not part of the exported URL. A link always opens on
  `zipped_divide`.

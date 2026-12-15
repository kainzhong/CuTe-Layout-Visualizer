---
title: Layout
parent: Basics
nav_order: 1
---

# Layout

`cute.make_layout(shape, stride=...)`: see where every coordinate of a layout
lands. Use it to check a layout you wrote, or to read one CuTe printed.

## What the grid shows

The grid has one cell per coordinate: rows are mode 0, columns are mode 1. Each
cell shows the offset the layout maps it to; its gray shade repeats every 8
offsets. See [Reading a layout grid](../index.md#reading-a-layout-grid) for
the **value / index / coord** toggles.

Omit the stride to get CuTe's default column-major strides. When the layout is a
bijection onto `[0, size)`, **Render Inverse** draws its inverse.

## Example: column-major vs row-major

| `(4,8):(1,4)` [Open ↗](../../?key=layout-%284%2C8%29%3A%281%2C4%29) | `(4,8):(8,1)` [Open ↗](../../?key=layout-%284%2C8%29%3A%288%2C1%29) |
| --- | --- |
| Offsets count down each column first. | Offsets count along each row first. |

Both are 4×8 grids holding the same 32 offsets. Only the order differs, and the
order is what the strides encode: stepping one row adds the mode-0 stride,
stepping one column adds the mode-1 stride. Toggle **index** to compare the cell's
own column-major position with its offset; they agree only for the column-major
layout.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=layout-%284%2C8%29%3A%281%2C4%29&amp;embed=1" data-label="(4,8):(1,4)" title="Live example: Layout: (4,8):(1,4)" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=layout-%284%2C8%29%3A%288%2C1%29&amp;embed=1" data-label="(4,8):(8,1)" title="Live example: Layout: (4,8):(8,1)" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: hierarchical modes

`((2,2),(2,2)):((1,4),(2,8))` [Open ↗](../../?key=layout-%28%282%2C2%29%2C%282%2C2%29%29%3A%28%281%2C4%29%2C%282%2C8%29%29)

Each axis has two sub-modes, flattened column-major: row `m` is `(m % 2, m / 2)`,
so the inner sub-mode (stride 1 down rows, stride 2 across columns) changes fastest.
The result is a 4×4 grid of 2×2 blocks: offsets 0–3 fill the top-left block,
4–7 the block below it, and so on. Turn on **coord** to see that the grid
coordinate is the flattened one, not the nested tuple.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=layout-%28%282%2C2%29%2C%282%2C2%29%29%3A%28%281%2C4%29%2C%282%2C8%29%29&amp;embed=1" title="Live example: Layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: coordinate (TMA) layouts

Strides written `k@i` are scaled basis strides: a step adds `k` to axis `i` of
an output *coordinate* instead of adding to a 1-D offset. TMA and identity
tensors are built from these.

- `(3,4):(1@1,1@0)` [Open ↗](../../?key=layout-%283%2C4%29%3A%281%401%2C1%400%29)
  is a transpose: cell `(m, n)` shows `(n, m)`.
- `(2,2) o (4,4):(1@0,1@1)` [Open ↗](../../?key=layout-%282%2C2%29+o+%284%2C4%29%3A%281%400%2C1%401%29)
  is an identity tensor with origin `(2,2)`, pasted as CuTe prints it. Every cell
  is shifted by the origin, so cell `(0,0)` shows `(2,2)`.

Cells show the output coordinate and are shaded by its axis-0 component, so
cells in the same output row share a shade.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=layout-%283%2C4%29%3A%281%401%2C1%400%29&amp;embed=1" data-label="(3,4):(1@1,1@0)" title="Live example: Layout: (3,4):(1@1,1@0)" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=layout-%282%2C2%29+o+%284%2C4%29%3A%281%400%2C1%401%29&amp;embed=1" data-label="(2,2) o (4,4):(1@0,1@1)" title="Live example: Layout: (2,2) o (4,4):(1@0,1@1)" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

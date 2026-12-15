---
title: Local Tile
parent: Layout Operations
nav_order: 6
---

# Local Tile

`cute.local_tile(A, tiler, coord[, proj])`: cut A into tiles and keep the one(s)
`coord` picks. It is [`zipped_divide`](zipped_divide.md) followed by a slice of the
"which tile" mode. This is how a CTA gets its block of a global tensor.

## What you see

- **A**: all of A. Only what the coord selected is colored, one color per
  selected tile, with a dark border. Everything gray is what `local_tile`
  discards. The caption reads, for example, `A 8×8 — 1 of 4 tiles selected`.
- **The tile**: the first selected tile on its own, in tile-local coordinates.
  Its values are offsets into A, base offset included, so they match the colored
  cells above. The caption gives the tile's index and its offset.

The result box prints `local_tile(...) = <layout> + offset N`. Slicing yields a
layout and a constant base offset, and a layout cannot hold a constant, so the
two are printed separately. For a coordinate (basis-strided) A, the box prints
`at origin (x,y)` instead.

The coord has one entry per tile mode. A number picks that tile. `_` (or `None`,
or a missing trailing entry) **keeps** the mode: every tile along it survives,
and the tile index becomes an extra mode of the result.

## Example: pick one tile

`A = (8,8):(1,8)`, tiler `(4,4)`, coord `(0,1)` [Open ↗](../../?key=local_tile-%288%2C8%29%3A%281%2C8%29-%284%2C4%29-%280%2C1%29)

A holds 2×2 tiles of 4×4. Coord `(0,1)` is tile row 0, tile column 1: rows 0–3,
columns 4–7. The tile pane starts at 32 and ends at 59. The result is
`(4,4):(1,8) + offset 32`. The layout is the same for every tile, and the offset
32, A's value at `(0,4)`, says where this one starts.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=local_tile-%288%2C8%29%3A%281%2C8%29-%284%2C4%29-%280%2C1%29&amp;embed=1" title="Live example: Local Tile" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: `_` keeps a mode

Same A and tiler, coord `(_,1)` [Open ↗](../../?key=local_tile-%288%2C8%29%3A%281%2C8%29-%284%2C4%29-%28_%2C1%29)

Both tiles in tile column 1 survive, top-right in one color and bottom-right in
another (`2 of 4 tiles selected`). The result `(4,4,2):(1,8,4) + offset 32`
has a third mode of extent 2: the kept tile index, with stride 4 because the
lower tile starts 4 offsets later. The tile pane still shows only the first
selected tile. `(_,_)` keeps all tiles. The TMA flow does this before
`tma_partition`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=local_tile-%288%2C8%29%3A%281%2C8%29-%284%2C4%29-%28_%2C1%29&amp;embed=1" title="Live example: Local Tile" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: `proj` for a GEMM operand

`A = (32,64):(64,1)` as `mA` (M×K), tiler `(8,16,4)`, coord `(1,2,_)`, proj
`(1,_,1)` [Open ↗](../../?key=local_tile-%2832%2C64%29%3A%2864%2C1%29-%288%2C16%2C4%29-%281%2C2%2C_%29-%281%2C_%2C1%29)

`proj` drops the tiler's N mode, leaving `(8:1, 4:1)`, and the coord's N entry
`2` is ignored. Render normalizes the fields to proj `(1, _, 1)` and coord
`(1, _, _)`. M tile 1 is rows 8–15, and the kept K mode keeps all 16 tiles of
width 4 along it, so the whole row band is colored. The result
`(8,4,16):(64,1,4) + offset 512` is gA's `(BLK_M, BLK_K, k)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=local_tile-%2832%2C64%29%3A%2864%2C1%29-%288%2C16%2C4%29-%281%2C2%2C_%29-%281%2C_%2C1%29&amp;embed=1" title="Live example: Local Tile" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Mode 0 of the result is unpacked one level, not flattened. A nested tile
  `((2,2),(4,2))` comes back as two modes that are still tuples. TMA code calls
  `group_modes(x, 0, 2)` to fold it back.
- Write proj as values, `(1, x, 1)` or `(1, None, 1)`. C++'s `Step<_1, X, _1>`
  is rejected with an explanation.
- With more than 8 selected tiles, colors repeat.

---
title: partition_shape_A / B / C
parent: MMA
nav_order: 4
---

# partition_shape_A / B / C

`tiled_mma.partition_shape_A(shape)` (and `_B`, `_C`): the shape one thread's
partition of a tile of that shape would have, with no thread, tensor or strides.
Use it to size a fragment or buffer before any tensor exists.

## What you see

Two grids, matching the first two of [partition_A / B / C](partition_abc.md):

1. **One TiledMMA tile**: the atom times the warps along each axis, with each
   cell's owning `T/V` pairs, as on [make_tiled_mma](make_tiled_mma.md). A cell
   shared by a broadcast lists every owner, such as `T0/V0` and `T64/V0`.
   **value** (on by default) adds the cell's column-major index in the tile.
   Mode 0 of the result is one thread's share of this tile. A WGMMA
   shared-memory operand is one uniform green block.
2. **Rest modes over the shape**: one cell per tile position, labeled `(i,j)`
   (**coord**, on by default) and `@(row,col)`, the element where that tile
   starts. Its header writes the result as mode 0 + this grid + any trailing
   modes, which pass through unchanged.

The text box prints the returned shape and `make_fragment_X(shape)`, the same
shape with compact column-major strides. **make_fragment** opens it in
[make_fragment_A / B / C](make_fragment_abc.md).

## Example: A with a k-loop mode

Four warps `(2,2,1)` of m16n8k16, shape `(64,48,4)` [Open ↗](../../?key=partition_shape_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-na-%2864%2C48%2C4%29)

- Result: `((2,2,2),2,3,4)`. Grid 1 is a 32×16 tile (atom 16×16 × 2 warps
  along M); each thread holds `(2,2,2)` of it.
- Grid 2 is 2×3: cell `(1,2)` starts at `@(32,32)`. The trailing `4` is the
  k-loop, copied through.
- `make_fragment_A(shape) = ((2,2,2),2,3,4):((1,2,4),8,16,48)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=partition_shape_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-na-%2864%2C48%2C4%29&amp;embed=1" title="Live example: partition_shape_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: permutation_mnk is ignored

Same TiledMMA with `permutation_mnk = ((2,32):(32,1),32,16)`, shape `(128,48)` [Open ↗](../../?key=partition_shape_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%28%282%2C32%29%3A%2832%2C1%29%2C32%2C16%29-%28128%2C48%29)

The result is `((2,2,2),4,3)`: Rest is flat. `partition_A` on a `(128,48)`
tensor with the same TiledMMA returns `((2,2,2),(2,2),3)`. Same sizes, but
`partition_shape` does not nest Rest M (see
[partition_A / B / C](partition_abc.md)).
Grid 1 is the tile without the permutation, and its header says so.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=partition_shape_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%28%282%2C32%29%3A%2832%2C1%29%2C32%2C16%29-%28128%2C48%29&amp;embed=1" title="Live example: partition_shape_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- This follows CuTeDSL, not C++ CuTe. An extent smaller than one tile rounds up
  to 1 with a warning (shape `(16,64)` for A gives `((2,2,2),1,4)`), and an
  extent that neither divides nor is a multiple of the tile is an error.
- For a WGMMA shared-memory A or B there is no register fragment:
  `make_fragment_X(shape)` is reported as not available, because CuTeDSL
  builds that fragment from a partitioned SMEM tensor.

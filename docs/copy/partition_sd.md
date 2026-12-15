---
title: partition_S / D
parent: Copy
nav_order: 9
---

# partition_S / D

`tiled_copy.get_slice(t).partition_S(tensor)` (or `partition_D`): see how a
TiledCopy divides a whole tensor for one thread, and what layout that thread's
fragment has. Use it to read a `tSgS` / `tDsD` layout such as
`((CPY_V, CPY_X), REST_M, REST_N, k)`.

## What you see

The TiledCopy comes from another tab: **Decode from Pasteboard** accepts an
Export URL from [make_tiled_copy](make_tiled_copy.md),
[make_tiled_copy_tv](make_tiled_copy_tv.md) or
[make_tiled_copy_A / B / C](make_tiled_copy_abc.md). The tensor is the plain,
undivided tensor; CuTe divides it by `Tiler_MN` itself.

The result has three levels, and the tab draws one grid for each. Every grid
is badged with the memory space of the S or D tensor. The **blue layout** at
the top of each grid is the part of `zipped_divide(tensor, Tiler_MN)` that the
grid draws. Read top to bottom, the three blue layouts together make up the
whole tensor.

1. **One tile.** One `Tiler_MN` tile in tile-local coordinates. Each cell is
   labeled `T#` `V#`, the thread and value that own it. The selected thread's
   cells are in color, and the other cells stay labeled in gray. Within a
   thread, brightness gives the atom invocation (`FrgX`): values copied by the
   same instruction share a shade. The header gives `FrgV` (values per atom)
   and `FrgX` (atoms per thread per tile). Every tile is partitioned the same
   way, so this grid is drawn only once.
2. **Tiles over the (M, N) plane.** One cell per tile. Each cell shows the
   index you would type, `tSgS(_, i, j)`, and the tile's origin `(m, n)`. With
   **value**, the origin becomes the tile's offset (`@…`).
3. **Untiled modes.** One cell per index of each tensor mode past the tiler's
   rank, typically the k-loop and the pipeline stage. A single mode is drawn as
   a row. **value** shows the offset each step adds. The grid is hidden when the
   tensor has no such modes.

The result box prints the returned layout. Leave **Thread index** empty to
color every thread: the layout is the same for all of them, and only the
starting offset depends on the thread.

## Example: a k-loop mode

SIMT TiledCopy `CopyUniversalOp`, 32 bits of `half_t`, TV
`((8,4),(2,2)):((16,2),(8,1))`, tiler `(8,16)`, thread 5, tensor
`(16, 32, 3):(1, 16, 512)`
[Open ↗](../../?key=partition_sd-url-S-%253Fkey%253Dmake_tiled_copy%252Duniversal%252D32%252Dhalf_t%252D%28%288%252C4%29%252C%282%252C2%29%29%253A%28%2816%252C2%29%252C%288%252C1%29%29%252D%288%252C16%29-5-%2816%2C+32%2C+3%29%3A%281%2C+16%2C+512%29)

`partition_S = ((2,2),2,2,3):((16,1),8,256,512)`.

- **Grid 1** (`(8,16):(1,16)`): T5 owns `(0,10)` V0, `(0,11)` V1, `(1,10)` V2
  and `(1,11)` V3. `FrgV=2`, because one 32-bit copy moves 2 `half_t`. V0–V1 and
  V2–V3 are two invocations (`FrgX=2`), drawn in two shades. This is the
  result's first mode `(2,2):(16,1)`: V0 → V1 moves one column (+16), and the
  second invocation moves one row (+1).
- **Grid 2** (`(2,2):(8,256)`): 2×2 tiles. Tile `(1,0)` starts at `(8,0)` and
  tile `(0,1)` at `(0,16)`. With **value**, they read `@8` and `@256`, the
  result's Rest modes `2:8` and `2:256`.
- **Grid 3** (`(3):(512)`): the third tensor mode, never tiled, drawn as
  `(0) (1) (2)`. With **value** they read `@0`, `@512` and `@1024`. That is the
  trailing `3:512`, the stride your k-loop advances by.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=partition_sd-url-S-%253Fkey%253Dmake_tiled_copy%252Duniversal%252D32%252Dhalf_t%252D%28%288%252C4%29%252C%282%252C2%29%29%253A%28%2816%252C2%29%252C%288%252C1%29%29%252D%288%252C16%29-5-%2816%2C+32%2C+3%29%3A%281%2C+16%2C+512%29&amp;embed=1" title="Live example: partition_S / D" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- For SIMT copies, `partition_S` and `partition_D` give the same layout over
  their tensors. With ldmatrix they differ: S follows the address lanes and D
  the receiving registers.
- An amber warning (for example, a tiler that does not divide the tensor)
  still draws, because CuTeDSL returns the layout. The copy that uses it may
  then fail or read out of bounds.
- The tab takes a rank-2 tiler and at most two untiled modes. That is a limit
  of the three grids, not of CuTe.

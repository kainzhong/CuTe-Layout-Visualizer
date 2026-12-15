---
title: tma_partition
parent: Copy
nav_order: 8
---

# tma_partition

`cpasync.tma_partition(atom, cta_coord, cta_layout, smem_tensor, gmem_tensor)`:
split an SMEM tile and the matching GMEM coordinate tensor into
instruction-sized pieces, returning `tAsA` and `tAgA`. Use it to see how many
TMA instructions a tile takes and which coordinate selects each one at
`cute.copy`.

## What you see

`tma_partition` moves no data, so there is no SRC → DST pair. Two grids are
stacked instead, sharing one color scheme. **One cell is one atom pass**, the
region one TMA instruction copies, not one element. Brightness says which pass
covers it, and the header gives the pass's size in elements.

- **tAsA**: one SMEM tile. If the SMEM tensor has a stage mode, the stages sit
  side by side, split by red lines, one hue each. Within a stage the passes are
  consecutive SMEM ranges, because the split is taken in SMEM order.
- **tAgA**: every tile of the GMEM tensor's Rest, one hue per tile, outlined in
  red. Each tile carries the same pass pattern, because `tma_partition` splits
  mode 0 only and passes Rest through. Cells are placed by GMEM coordinate:
  axis 0 down, axis 1 across.

Each cell is labeled with the coordinate that selects it, as you would type it
at the copy:

- `[(None,1), (0,0)]` means pass 1 of tile `(0,0)`.
- When the tile is a single pass, the label starts with `None`, as in
  `[None, (0,0)]`.

**value** adds the SMEM offset the pass starts at (tAsA) or its GMEM
coordinate (tAgA). Type an index in **Highlight instruction** to show one pass
and gray the rest.

The result box prints `tAsA` and `tAgA` as CuTeDSL does, followed by the
`cute.copy` call that uses them. The atom section prints the atom the way CuTe
does. You give `N`, the values one instruction moves, which
[make_tiled_tma_atom](make_tiled_tma_atom.md) derives from its box.

## Example: four passes per tile, two stages

`N = 32` floats, SMEM `((4, 32), 2):((32, 1), 128)`, GMEM `((4, 32), (2, 2)):((1@1, 1@0), (4@1, 32@0))`
[Open ↗](../../?key=tma_partition-32-float-3%2C4%2C3-%28%284%2C+32%29%2C+2%29%3A%28%2832%2C+1%29%2C+128%29-%28%284%2C+32%29%2C+%282%2C+2%29%29%3A%28%281%401%2C+1%400%29%2C+%284%401%2C+32%400%29%29-tma_g2s)

The GMEM tensor is the TMA tensor of a K-major `(8, 64)` float matrix, tiled
4×32 (M×K). One pass is 32 floats, one 128 B row of the tile, so each tile takes
4 passes: `tAsA = ((32,4),2):((1,32),128)`.

- **tAsA** has 4 rows (passes 0–3) by 2 stages. With **value** on, each cell
  shows the SMEM offset where its pass starts, `tAsA((0, i), s) = 32·i + 128·s`:
  stage 0's passes start at 0, 32, 64 and 96, and stage 1's at 128, 160, 192
  and 224.
- **tAgA** is 2×8 cells. Tile `(0,0)` is the first 4 cells of the top row, and
  tile `(1,0)` the next 4. Tile `(0,1)` starts the second row. With **value**
  on, `[(None,1), (0,0)]` shows `(0,1)` and `[(None,0), (0,1)]` shows `(32,0)`.

The rows are K and the columns M because a K-major tensor's TMA coordinate
puts K first (axis 0).

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=tma_partition-32-float-3%2C4%2C3-%28%284%2C+32%29%2C+2%29%3A%28%2832%2C+1%29%2C+128%29-%28%284%2C+32%29%2C+%282%2C+2%29%29%3A%28%281%401%2C+1%400%29%2C+%284%401%2C+32%400%29%29-tma_g2s&amp;embed=1" title="Live example: tma_partition" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: one pass per tile, at production scale

`N = 2048` `bfloat16_t`, SMEM `((32, 64), 2):((64, 1), 2048)`, GMEM `((32, 64), (12, 4)):((1@1, 1@0), (32@1, 64@0))`
[Open ↗](../../?key=tma_partition-2048-bfloat16_t-3%2C4%2C3-%28%2832%2C+64%29%2C+2%29%3A%28%2864%2C+1%29%2C+2048%29-%28%2832%2C+64%29%2C+%2812%2C+4%29%29%3A%28%281%401%2C+1%400%29%2C+%2832%401%2C+64%400%29%29-tma_g2s)

The whole 32×64 tile (4 KB) is one instruction, so every tile is a single cell
labeled `[None, (m,k)]`. tAgA is 4 rows (K tiles) by 12 columns (M tiles), 48
cells. `tAgA = (((64,32),1),(12,4)):(((1@0,1@1),0),(32@1,64@0))`: the size-1
mode is the single pass.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=tma_partition-2048-bfloat16_t-3%2C4%2C3-%28%2832%2C+64%29%2C+2%29%3A%28%2864%2C+1%29%2C+2048%29-%28%2832%2C+64%29%2C+%2812%2C+4%29%29%3A%28%281%401%2C+1%400%29%2C+%2832%401%2C+64%400%29%29-tma_g2s&amp;embed=1" title="Live example: tma_partition" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Enter both tensors already grouped as `(tile, Rest...)`: mode 0 is the tile.
  A tensor whose mode 0 is a plain number is treated as one tile with no Rest.
- The swizzle picker changes nothing here. `tma_partition` strips the swizzle
  first, as `make_tiled_tma_atom` does.
- An amber warning when the tile takes several passes means a pass is not a
  multiple of 128 B. Later passes would then start at misaligned SMEM addresses,
  which the GPU rejects.
- The store Op gives the same partition; only the `cute.copy` line changes.

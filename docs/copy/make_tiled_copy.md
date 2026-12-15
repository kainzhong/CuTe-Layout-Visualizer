---
title: make_tiled_copy
parent: Copy
nav_order: 2
---

# make_tiled_copy

`cute.make_tiled_copy(atom, layout_tv, tiler_mn)`: replicate one copy atom over a
tile of threads. This is the primitive constructor that the other `make_tiled_copy*`
functions call. Use it to check that a `layout_tv` covers its tile and how the
atom's instructions are spread over threads. To derive `layout_tv` from a thread
layout and a value layout instead, use [make_tiled_copy_tv](make_tiled_copy_tv.md).

## What you see

- **Copy_Atom strip** (top): the atom alone, drawn exactly as in
  [make_copy_atom](make_copy_atom.md).
- **TiledCopy tile**: one `Tiler_MN` tile, `M` rows by `N` columns, as **SRC → DST**
  panes. Each cell shows the thread and value that own it, read as a
  [TV grid](../index.md#reading-a-thread-value-tv-grid). `layout_tv(t, v)`
  returns a column-major offset into this tile, and the **value** toggle prints it.
- **SIMT Ops**: the two panes are identical. Hue is the thread. When a thread
  issues several instructions (`FrgX > 1`), its later instructions are drawn in
  darker shades of the same hue.
- **ldmatrix / stmatrix**: the panes differ. The register side (DST for
  ldmatrix, SRC for stmatrix) *is* `layout_tv`. The address side is derived from
  the atom: which lane supplies the 16 B row address covering each cell. Threads
  32k … 32k+31 form warp k. Lanes whose address the instruction ignores appear
  as faint gray labels in the live lane's cell.

The result box gives `TiledNumThr`, `TiledNumVal`, values per instruction
(`FrgV`) and instructions per thread (`FrgX`). For SIMT Ops it also checks
whether each instruction's values are adjacent (vectorizable). For warp Ops it
checks whether each address lane's 16 B lies along one tile axis. **Highlight
thread** dims every other thread and lists the chosen thread's coordinates
below the tile.

## Example: SIMT, two instructions per thread

`CopyUniversalOp`, `half_t`, 32 bits; `layout_tv = ((8,4),(2,2)):((16,2),(8,1))`,
`Tiler_MN = (8, 16)`
[Open ↗](../../?key=make_tiled_copy-universal-32-half_t-%28%288%2C4%29%2C%282%2C2%29%29%3A%28%2816%2C2%29%2C%288%2C1%29%29-%288%2C+16%29)

The atom strip is `V0 V1`: a 32-bit copy of `half_t` moves 2 elements. In the
8×16 tile, `T0` holds `V0 V1` at `(0,0)`, `(0,1)` and `V2 V3` at `(1,0)`, `(1,1)`.
The second pair is darker because it is T0's second instruction (`FrgX = 2`).
Row 0 runs `T0 … T7`, and row 2 starts with `T8`. The ✓ line says T0's first two values
are adjacent along N, so a row-major tensor lets each pair move as one 32-bit
access.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_copy-universal-32-half_t-%28%288%2C4%29%2C%282%2C2%29%29%3A%28%2816%2C2%29%2C%288%2C1%29%29-%288%2C+16%29&amp;embed=1" title="Live example: make_tiled_copy" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: ldmatrix, SRC and DST differ

`warp.LdMatrix8x8x16bOp`, `.x2`, `half_t`;
`layout_tv = ((4,8),(2,2,2)):((32,1),(16,8,128))`, `Tiler_MN = (16, 16)`
[Open ↗](../../?key=make_tiled_copy-ldmatrix-128-half_t-%28%284%2C8%29%2C%282%2C2%2C2%29%29%3A%28%2832%2C1%29%2C%2816%2C8%2C128%29%29-%2816%2C+16%29-2-0)

One warp, two `.x2` instructions (the title says "1 warp × 2 instructions").

- **DST** is `layout_tv`, the m16n8k16 MMA A fragment: `T0` holds `(0,0)`,
  `(0,1)`, `(8,0)`, `(8,1)` as `V0…V3` (first instruction) and `(0,8)`,
  `(0,9)`, `(8,8)`, `(8,9)` as `V4…V7`.
- **SRC** is the address side: row `m` is addressed by lane `m`, so row 0 is
  `T0/V0 … T0/V15` across both instructions. `.x2` reads only 16 addresses, so
  `T16 … T31` appear as gray labels under rows 0–15.

The result box confirms every address row runs along N, so a row-major SMEM tile
gives each lane one contiguous 16 B row.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_copy-ldmatrix-128-half_t-%28%284%2C8%29%2C%282%2C2%2C2%29%29%3A%28%2832%2C1%29%2C%2816%2C8%2C128%29%29-%2816%2C+16%29-2-0&amp;embed=1" title="Live example: make_tiled_copy" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- `Tiler_MN` need not match `layout_tv`'s shape. They meet only through the tile
  offsets. Every cell must be covered, and an uncovered or out-of-range cell is an
  error.
- With a broadcast `layout_tv` (a stride-0 thread mode, as
  `make_tiled_copy_A/B` produce), the SIMT tile labels each cell with its lowest
  claimant. The ldmatrix panes list every claimant and outline the cell in red.
- Tiler strides such as `(8:1, 16:2)` are accepted but do not change the
  picture. They place the tile in a tensor, and this tab has no tensor; see
  [partition_S / D](partition_sd.md).

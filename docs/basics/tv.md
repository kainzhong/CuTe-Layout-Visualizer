---
title: TV Layout
parent: Basics
nav_order: 2
---

# TV Layout

A thread–value (TV) layout maps `(thread, value)` to a position in an `(M, N)`
tile. TiledCopy and TiledMMA are built from these, and `cute.make_layout_tv(thr_layout, val_layout)`
builds one. Use this tab to see which thread owns which element of a tile, and to
check one warp's accesses for GMEM coalescing and SMEM bank conflicts.

## What the grid shows

The grid is the `M×N` tile: rows are `m`, columns are `n`. The TV layout's output
is a column-major index `m + n·M` into the tile. The tile is only a shape.

- A cell labeled `T5` / `V2` holds value 2 of thread 5, and its color identifies
  the thread. The 8 colors repeat every 8 threads. See
  [Reading a thread–value grid](../index.md#reading-a-thread-value-tv-grid).
- **value** adds the TV layout's output for the cell, `m + n·M`.
- A gray `—` cell is owned by no `(thread, value)`. A red outline with several
  `T/V` lines means two threads claim the same cell.
- **Highlight thread / warp** and **Highlight value / values** (an id or a
  `start:stop` range) can be combined, and dim every other cell.
- The title counts threads, values and the tile, for example
  `32 threads × 4 values — 8×16 tile`.

There are two ways to give the input. You can type the **TV Layout** and **Tile**
directly, or fill in `thr_layout` and `val_layout` and press **Compute**, which
writes the `make_layout_tv` result into those two fields.

## Example: thread and value layouts

`thr_layout = (4,8):(8,1)`, `val_layout = (2,2):(2,1)` [Open ↗](../../?key=tv-2-%284%2C8%29%3A%288%2C1%29-%282%2C2%29%3A%282%2C1%29)

Compute fills in TV `((8,4),(2,2)):((16,2),(8,1))` and tile `(8, 16)`. Each
thread owns a 2×2 block. T0's values V0–V3 sit at `(0,0)`, `(0,1)`, `(1,0)` and
`(1,1)`. Thread ids run along the row (T1 at columns 2–3, …, T7 at columns 14–15),
and T8 starts the next pair of rows. That is the row-major 4×8 thread layout,
with each thread scaled up to a 2×2 block. With **value** on, T0V1 at `(0,1)`
shows `8 = 0 + 1·8`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=tv-2-%284%2C8%29%3A%288%2C1%29-%282%2C2%29%3A%282%2C1%29&amp;embed=1" title="Live example: TV Layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a TV layout typed directly

TV `((16,2),(8,1)):((1,128),(16,0))`, tile `(16, 16)` [Open ↗](../../?key=tv-1-%28%2816%2C2%29%2C%288%2C1%29%29%3A%28%281%2C128%29%2C%2816%2C0%29%29-%2816%2C+16%29)

This is the source (SRC) map of an `ldmatrix .x4` from `make_tiled_copy_A`. The thread mode
`(16,2):(1,128)` puts lanes 0–15 on rows 0–15 and lanes 16–31 on the same rows,
starting at column 8, since `128 = 8·16`. The value mode `(8,1):(16,0)` steps one column
(16 indices in a 16-row tile) per value. So T0 owns row 0, columns 0–7, and T16
owns row 0, columns 8–15. Every cell is covered exactly once.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=tv-1-%28%2816%2C2%29%2C%288%2C1%29%29%3A%28%281%2C128%29%2C%2816%2C0%29%29-%2816%2C+16%29&amp;embed=1" title="Live example: TV Layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: Check Coalesced Read (GMEM)

Open the [thr/val example](../../?key=tv-2-%284%2C8%29%3A%288%2C1%29-%282%2C2%29%3A%282%2C1%29),
expand **Check Coalesced Read (GMEM)**, click **Row-major** (fills
`(8, 16):(16, 1)`), keep `half_t`, and click **Show coalesced-read view**. The
URL does not carry these settings, so set them after opening the link.

Colors now mark warp-wide memory issues, not threads. Each cell shows its GMEM
offset and the 32-byte sector it falls in (`§`). The summary above the grid says
**vector width 2** (each thread's V0, V1 are adjacent), 2 memory issues, each
touching 4 sectors, **✓ Fully coalesced**. The first issue is the even rows: row 0
holds offsets 0–15, all in `§0`. Click **Col-major** instead: the width drops to
1, there are 4 issues, and each touches 8 sectors for a 2-sector payload,
**✗ Not coalesced**.

## Example: Check Bank Conflict (SMEM)

Open the [ldmatrix example](../../?key=tv-1-%28%2816%2C2%29%2C%288%2C1%29%29%3A%28%281%2C128%29%2C%2816%2C0%29%29-%2816%2C+16%29)
and click the preset **ldmatrix .x4 SRC, 64-wide K-major SMEM, no swizzle**. The
preset sets everything the URL cannot: SMEM layout `(16, 16):(64, 1)`, `half_t`,
highlight value `0`, and the bank view.

Each cell gains `#bank`, the 4-byte SMEM bank of its element. Cell colors still
identify threads. With V0 highlighted, one cell per lane remains.
Lanes 0–7 (rows 0–7, column 0) all show `#0`: the eight row addresses of one
`ldmatrix` phase hit the same bank, which is an 8-way conflict. Click
**Same, 128B swizzle**: those lanes now show `#0, #4, #8, …, #28`. Each lane's
16-byte row spans 4 banks, so the phase covers all 32 banks without a conflict.
The bank filter draws an amber edge around every cell in one bank.

## Notes

- To get a row-major picture, change the TV layout's strides, not the tile.
- The bank check's swizzle is in element units. For `half_t`, CuTe's 128B
  swizzle is `3, 3, 3`, not the byte form `Sw<3,4,3>` that a TMA printout shows.
- Opening a TV link clears any bank-check settings, since they belong to a
  different tile.

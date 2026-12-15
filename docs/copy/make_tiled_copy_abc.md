---
title: make_tiled_copy_A / B / C
parent: Copy
nav_order: 4
---

# make_tiled_copy_A / B / C

`cute.make_tiled_copy_A(copy_atom, tiled_mma)` (and `_B`, `_C`): build the
TiledCopy that moves one MMA operand between shared memory and the registers the
MMA reads or writes. Use it to check that a CopyAtom, such as `ldmatrix` for
A/B or `stmatrix` for the C epilogue, fits a TiledMMA.

## What you see

Two [TV grids](../index.md#reading-a-thread-value-tv-grid) over the same
operand tile: M×K for A, N×K for B, M×N for C. The title gives the tile size and
dtype. Rows and columns are the operand's logical coordinates, not shared-memory
offsets, so both panes line up cell for cell.

**Compare** picks the left pane:

- **SRC/DST**: the copy's two sides. For an A/B load, SRC (SMEM) shows which
  lane supplies the row address for each element, and DST (RMEM) shows which
  lane and register slot receives it. For the C store it is the other way
  around: SRC (RMEM) is the register side and DST (SMEM) the address side.
  ldmatrix lanes whose address is ignored (`.x1`, `.x2`) are left out of the
  address pane.
- **MMA/COPY**: the left pane is the TiledMMA's own operand map (RMEM), and the
  right is the copy's register side (DST for a load, SRC for a store). If the
  two match, the copy leaves every value in the register slot the MMA expects.

**Cell labels** switch between `T#V#` (**Show TVs**), warp (**Show Warps**)
and, for WGMMA, warpgroup labels. With **Show Warps**, a cell listing two warps
is loaded by both: A is shared by the warps along N, and B by the warps along M.
Type a thread or warp id to show only that unit's cells in color, in both panes.

The result box prints the constructed TiledCopy: `Tiler MN`, the tiled, SRC and
DST TV layouts, and how many copy instructions each warp issues.

## Example: A, ldmatrix .x4

Four warps `(2,2,1)`, `MmaF16BF16Op` m16n8k16, permutation `(32,32,16)`,
`LdMatrix8x8x16bOp.x4`, thread 0 focused
[Open ↗](../../?key=make_tiled_copy_ab-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-ldmatrix-4-0-16-tv-0-src_dst)

The tile is 32×16 `half_t` (M×K).

- **SRC**: T0 owns row 0, columns 0–7, as `V0 … V7`. It supplies the address of
  that 16-byte row. T16 addresses columns 8–15 of the same row.
- **DST**: T0 receives `(0,0)`, `(0,1)`, `(8,0)`, `(8,1)`, `(0,8)`, `(0,9)`,
  `(8,8)` and `(8,9)` as `V0 … V7`. The data crosses lanes inside the
  instruction.

Switch **Compare** to **MMA/COPY**. Both panes are now identical, because
ldmatrix delivers exactly the m16n8k16 A fragment. With the focus cleared and
**Show Warps** on, rows 0–15 read `W0` and `W2`, because warp 2 loads the same A
rows as warp 0.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_copy_ab-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-ldmatrix-4-0-16-tv-0-src_dst&amp;embed=1" title="Live example: make_tiled_copy_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: C, stmatrix epilogue

Same TiledMMA, operand C, `StMatrix8x8x16bOp.x4`, float accumulators stored
as `half_t`, thread 0 focused
[Open ↗](../../?key=make_tiled_copy_ab-C-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-stmatrix-4-0-16-tv-0-src_dst-half_t)

The tile is 32×32 (M×N), and the panes swap roles. **SRC (RMEM)** holds T0's
accumulator values at `(0,0)`, `(0,1)`, `(8,0)`, `(8,1)`, `(0,16)`, `(0,17)`,
`(8,16)` and `(8,17)`, the same slots **MMA/COPY** shows on the TiledMMA side.
**DST (SMEM)** is the address side: T0 writes row 0, columns 0–7, and T16
writes row 0, columns 16–23. The CopyAtom's dtype (`half_t` here) can differ
from the accumulator's, because the epilogue converts before storing.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_copy_ab-C-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-stmatrix-4-0-16-tv-0-src_dst-half_t&amp;embed=1" title="Live example: make_tiled_copy_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A WGMMA operand read from shared memory (B, or A with source SMEM) has no
  register fragment, so the tab refuses it. Use register A for WGMMA.
- C is refused when `atom_layout_mnk` replicates along both N and K. CuTe's
  `make_tiled_copy_C` would not match `partition_C` there.
- These are logical ownership maps. Alignment and contiguity of a real SMEM
  tensor are checked when it is partitioned
  ([partition_S / D](partition_sd.md)) and copied, not here.

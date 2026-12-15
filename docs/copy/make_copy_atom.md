---
title: make_copy_atom
parent: Copy
nav_order: 1
---

# make_copy_atom

`cute.make_copy_atom(op, dtype, num_bits_per_copy=...)`: see what one copy
instruction moves, and which thread holds which element on each side. Use it to
understand an Op before tiling it with [make_tiled_copy](make_tiled_copy.md).

## What you see

Two panes, **SRC → DST**, each badged with its memory space (GMEM, SMEM, RMEM,
TMEM). Section 0 shows the move; most Ops allow only one. Both panes draw the
same small tile, the elements one instruction covers. What a cell says depends
on the kind of Op:

- **SIMT Ops** (`CopyUniversalOp`, `cpasync.CopyG2SOp`, `CopyG2ROp`, ...): a
  single 1×N strip labeled `V0 … V(N-1)`, with N = `num_bits_per_copy / bits(dtype)`.
  One thread issues the whole instruction (`ThrID = 1:0`), so there is no thread
  to draw, and the two panes are always identical.
- **ldmatrix / stmatrix**: a [TV grid](../index.md#reading-a-thread-value-tv-grid)
  per side, colored by lane. The **address** side (SRC for ldmatrix, DST for
  stmatrix) shows which lane supplies the 16-byte row address for each row. The
  **register** side shows which lane ends up holding each element. The two
  maps cover the same cells but do not pair `(t, v)` with `(t, v)`, because the
  data crosses lanes inside the instruction. Lanes whose address `.x1` / `.x2`
  ignores appear as faint gray labels inside the live lane's cell.
- **tcgen05 TMEM load/store**: the TMEM pane is one uniform violet block, rows
  are TMEM lanes, and each cell reads `l<lane>` and `c<column>` (32-bit column).
  With a 16- or 8-bit dtype several elements share a column, written `c<col>.<e>`.
  The RMEM pane is a TV grid showing which thread and register slot receives
  each element.

The **value** toggle (ldmatrix and TMEM only) adds the layout's output to each
cell. The result box prints `ThrID`, `ValLayoutSrc` and `ValLayoutDst` as CuTe
does.

## Example: cp.async, one thread

`cpasync.CopyG2SOp`, `half_t`, 128 bits [Open ↗](../../?key=make_copy_atom-cpasync-128-half_t)

The panes read GMEM → SMEM and each holds one strip `V0 … V7`: 128 / 16 = 8
elements, `ValLayoutSrc = ValLayoutDst = (1,8):(0,1)`. The note under the result
is the real constraint: those 8 elements must be contiguous in both tensors when
the atom is applied. Switching to `float` halves the strip to 4.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_copy_atom-cpasync-128-half_t&amp;embed=1" title="Live example: make_copy_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: ldmatrix .x1, SRC and DST differ

`warp.LdMatrix8x8x16bOp`, `half_t`, `num_matrices = 1`
[Open ↗](../../?key=make_copy_atom-ldmatrix-128-half_t-1-0)

- **SRC (SMEM)**: an 8×8 tile where row `m` is addressed by lane `m`: row 0 is
  `T0/V0 … T0/V7`. Below each live label, `T8`, `T16` and `T24` are gray. Those
  lanes run the instruction but `.x1` discards their address. The amber warning
  says the same thing, and it is expected here.
- **DST (RMEM)**: the same 8×8 tile, now 2 elements per lane in row order: row 0
  holds `T0 V0, T0 V1, T1 V0, T1 V1, … T3 V1`, and row 1 starts with `T4`.

So lane 0 points at row 0 but receives only the first two elements of it. The
other six go to lanes 1–3.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_copy_atom-ldmatrix-128-half_t-1-0&amp;embed=1" title="Live example: make_copy_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: tcgen05 TMEM load

`tcgen05.Ld16x256bOp`, `half_t`, repeat x1
[Open ↗](../../?key=make_copy_atom-tmem_ld16x256b-32-half_t-1)

The TMEM pane is 16 lanes × 16 `half_t`. Cell `(0,0)` reads `l0 c0.0`, and
`(0,1)` reads `l0 c0.1`, the two halves of 32-bit column 0. In the RMEM pane
those two cells are `T0/V0` and `T0/V1`, `c1.0`/`c1.1` are `T0/V2`/`T0/V3`, and
lane 8 (row 8) starts with `T0/V4`. Thread 0 holds lanes 0 and 8, which is the
m16n8 MMA-fragment arrangement this shape exists for. With `float`, each cell is
a whole column (`c0`, `c1`, ...).

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_copy_atom-tmem_ld16x256b-32-half_t-1&amp;embed=1" title="Live example: make_copy_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- The directional SIMT Ops (`CopyG2ROp`, `CopyR2GOp`, ...) add memory
  attributes such as caching and ordering. They change the emitted PTX, not any
  cell, so they draw exactly like `CopyUniversalOp`.
- ldmatrix and TMEM Ops ignore `num_bits_per_copy`; the field is disabled.
- `LdMatrix16x8x8bOp` permutes its addresses: lane `t` does not address row `t`
  (lane 2 addresses row 8). The SRC pane shows the permutation.

---
title: make_mma_atom
parent: MMA
nav_order: 1
---

# make_mma_atom

`cute.make_mma_atom(op)`: see which thread holds which element of A, B and C
for one MMA instruction. Use it to read a fragment layout before tiling it with
[make_tiled_mma](make_tiled_mma.md).

## What you see

Three TV grids, one per operand, each over its own tile:

- **A** is `M×K`, **B** is `N×K` (so B's rows are N), **C** is `M×N`. A and B
  sit side by side because they share K. C spans the width below them.
- A register (**RMEM**) operand is drawn as a TV grid: cell `T5V2` is value 2 of
  thread 5, colored by thread. See
  [Reading a thread–value grid](../index.md#reading-a-thread-value-tv-grid).
- A WGMMA shared-memory (**SMEM**) operand is one flat green tile with no
  labels. Its TV layout has thread stride 0: every one of the 128 threads sees
  the whole operand through a descriptor, so there is no per-thread ownership to
  draw. **value** labels these cells with logical offsets, not physical SMEM
  addresses.
- **Highlight thread** keeps one thread's cells in color in all register grids
  at once. A thread's share of A, B and C is one fact spread over three tiles.
- The text box prints `tv_layout_A/B/C` and, for register operands, the
  elements and 32-bit registers per thread.

**Alternative View** rearranges the panes into the usual matmul picture:
`A (M×K)` at bottom left, `B` drawn as `K×N` above `C (M×N)`. B is only drawn
transposed, so its labels and **value** offsets stay the same. Without it, a
WGMMA M-major A or N-major B is drawn transposed to follow its major mode.

## Example: warp MMA, m16n8k16

`warp.MmaF16BF16Op(half_t, float, (16, 8, 16))` [Open ↗](../../?key=make_mma_atom-f16bf16-half_t-float-16)

- A is 16×16 with 8 values per lane. Row 0 reads
  `T0V0 T0V1 T1V0 T1V1 … T3V1`, then `T0V4 T0V5 …` from column 8. Lane `t`
  owns rows `t/4` and `t/4 + 8`, so row 8 starts with `T0V2 T0V3`.
- B is 8×16 (N×K) with 4 values per lane. Each lane owns a single row of B,
  `n = t/4`.
- C is 16×8 with 4 floats per lane, laid out like A's first 8 columns: row 0 is
  `T0V0 T0V1 T1V0 … T3V1`, row 8 is `T0V2 T0V3 …`.
- Highlight thread 5: it holds A cells in rows 1 and 9, columns 2, 3, 10, 11.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_mma_atom-f16bf16-half_t-float-16&amp;embed=1" title="Live example: make_mma_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: WGMMA with shared-memory A and B

`warpgroup.MmaF16BF16Op(half_t, float, (64, 64, 16), SMEM, K-major, K-major)` [Open ↗](../../?key=make_mma_atom-wg_f16bf16-half_t-float-16-64-SMEM-K-K-half_t)

- A (64×16) and B (64×16) carry **SMEM** badges and are uniform green. Their
  layouts are `(128,(64,16)):(0,(1,64))`: thread stride 0.
- C is a 64×64 **RMEM** fragment over 128 threads, 32 floats each. Warp `w`
  owns rows `16w … 16w+15`, so row 16 starts with `T32V0`. Within a warp the
  pattern is the warp MMA's C, repeated every 8 columns: column 8 of row 0 is
  `T0V4`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_mma_atom-wg_f16bf16-half_t-float-16-64-SMEM-K-K-half_t&amp;embed=1" title="Live example: make_mma_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Warp MMA layouts depend only on the Op family and K. `half_t` vs
  `bfloat16_t`, or a `half_t` vs `float` accumulator, changes the register
  count printed in the text box, not the grids.

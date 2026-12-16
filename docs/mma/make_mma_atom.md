---
title: make_mma_atom
parent: MMA
nav_order: 1
---

# make_mma_atom

`cute.make_mma_atom(op)`: see which thread (or, for Blackwell tcgen05, which
CTA) holds which element of A, B and C for one MMA instruction. Use it to read a fragment layout before tiling it with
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
- **Cell labels** picks the unit each cell is labelled and colored by:
  **Show TVs** (thread and value), **Show Warps**, **Show Warp Groups** (WGMMA)
  or **Show CTAs** (tcgen05). A mode that names no unit of the chosen Op is
  disabled: a tcgen05 atom offers only Show CTAs.
- The highlight box below it keeps one unit's cells in color in all grids at
  once. A thread's share of A, B and C is one fact spread over three tiles.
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

## Example: tcgen05, a 2-CTA pair

`tcgen05.MmaF16BF16Op(bfloat16_t, float, (256, 128, 16), CtaGroup.TWO, OperandSource.SMEM, K-major, K-major)` [Open ↗](../../?key=make_mma_atom-tc_f16bf16-bfloat16_t-float-16-128-SMEM-K-K-bfloat16_t-256-2)

A tcgen05 MMA is issued by one thread, so its TV layouts have no per-thread
ownership. The "thread" mode is the **CTA**: one CTA, or the two CTAs of a pair
(`ThrID = 2:1`). The grids are colored by CTA.

- A is 256×16 in **SMEM**: CTA0 owns rows 0–127, CTA1 rows 128–255. Each CTA
  stages its own half in its own shared memory.
- B is 128×16 in **SMEM**: CTA0 owns rows 0–63, CTA1 rows 64–127. Every row of
  C still uses all 128 rows of B, so the instruction reads the peer CTA's half.
- C is 256×128 in **TMEM** (tensor memory, not registers), split like A: each
  CTA's TMEM holds its own 128 rows.
- Highlight CTA 1 to see one CTA's share of all three operands.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_mma_atom-tc_f16bf16-bfloat16_t-float-16-128-SMEM-K-K-bfloat16_t-256-2&amp;embed=1" title="Live example" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: tcgen05, A from TMEM

`tcgen05.MmaF16BF16Op(half_t, float, (128, 64, 16), CtaGroup.ONE, OperandSource.TMEM, K-major, N-major)` [Open ↗](../../?key=make_mma_atom-tc_f16bf16-half_t-float-16-64-TMEM-K-MN-half_t-128-1)

- With one CTA every cell is `CTA0`; the picture is about memory spaces: A
  carries a **TMEM** badge, B **SMEM**, C **TMEM**.
- B is N-major, so it is drawn transposed (16×64, K×N) to follow its major
  mode. A read from TMEM is always K-major.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_mma_atom-tc_f16bf16-half_t-float-16-64-TMEM-K-MN-half_t-128-1&amp;embed=1" title="Live example" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Warp MMA layouts depend only on the Op family and K. `half_t` vs
  `bfloat16_t`, or a `half_t` vs `float` accumulator, changes the register
  count printed in the text box, not the grids.
- tcgen05 layouts depend only on M, N, K and the CTA group. Only combinations
  that executed correctly on SM100 are offered, which is stricter than
  CuTeDSL's own checks: `bfloat16_t` needs a `float` accumulator, a 1-CTA I8
  MMA with N above 32 needs a multiple of 16, I8 reads A from SMEM only, and a
  2-CTA M = 128 MMA does not offer A from TMEM. `MmaF8F6F4Op` offers its 8-bit
  types; the 6- and 4-bit types are not offered yet.

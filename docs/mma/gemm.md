---
title: gemm
parent: MMA
nav_order: 6
---

# gemm

`cute.gemm(tiled_mma, D, A, B, C)`: see how one call sweeps a thread's
partitioned A, B and C fragments. Use it to check that fragment shapes agree
and how many TiledMMA steps one call performs.

## What you see

The inputs are a TiledMMA (decode a `make_tiled_mma` URL) and per-thread
fragments for A, B and C, as returned by [partition_A / B / C](partition_abc.md)
or [make_fragment_A / B / C](make_fragment_abc.md). D always equals C here.

**The dispatch rules table** lists the five rank rules `cute.gemm` uses to
normalize its arguments, and marks the one applied to your inputs **Applied**.
In practice the fragments land on one of two:

- **[4]** `(V,M) × (V,N) → (V,M,N)`: one K slice.
- **[5]** `(V,M,K) × (V,N,K) → (V,M,N)`: gemm also loops over K, accumulating
  into C.

Rule [1] is struck through because the current CuTeDSL backend rejects it, and
[2]/[3] need V = 1 for C, which no MMA accumulator has.

**The three grids** are drawn in fragment units, not matrix elements. Every
cell is labeled `TiledMMA`: an A or B cell is the operand block one TiledMMA
step reads, and a C/D cell is the accumulator block it updates. A is **M×K**,
B is **N×K** and C/D is **M×N**, where M, N and K are the fragments' Rest
extents. **Alternative View** draws B as K×N above C, as on
[make_mma_atom](make_mma_atom.md). The V mode is not drawn: it is one
instruction's operand, consumed whole. The **value / index / coord** toggles
add, per cell, `@n` (the fragment offset where that block starts), the block's
flat index, and its fragment coordinate with V written `_`, such as `(_,1,2)`.

**The K picker** (Highlight K) appears only for rule [5]. It colors A's
column `k` and B's column `k` (row `k` in Alternative View): the blocks that
feed one accumulation step into every C/D cell. The other K blocks stay gray.

The text box gives three products: one TiledMMA step in scalars, the gemm in
TiledMMA steps, and the final matmul in scalars.

## Example: one K slice, rule [4]

Four warps `(2,2,1)`, `permutation_mnk = (32,32,16)`; A `((2,2,2),4):((1,2,4),16)`,
B `((2,2),8):((1,2),8)`, C `((2,2),4,8):((1,2),4,16)` [Open ↗](../../?key=gemm-f16bf16-half_t-half_t-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-%28%282%2C2%2C2%29%2C4%29%3A%28%281%2C2%2C4%29%2C16%29-%28%282%2C2%29%2C8%29%3A%28%281%2C2%29%2C8%29-%28%282%2C2%29%2C4%2C8%29%3A%28%281%2C2%29%2C4%2C16%29-same-0-mk_nk_mn)

A is 4×1, B is 8×1 and C/D is 4×8: 32 steps, each one A × B product. The text
box reads: one step `(32, 16) @ (16, 16) = (32, 16)`; the gemm
`(4, 1) @ (1, 8) = (4, 8)`; the result `(128, 16) @ (16, 128) = (128, 128)`.
The step is the atom times the warps, 32×16×16, not the 32×32 permutation tile:
the permutation's repeat is already counted in the fragments' Rest modes.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=gemm-f16bf16-half_t-half_t-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-%28%282%2C2%2C2%29%2C4%29%3A%28%281%2C2%2C4%29%2C16%29-%28%282%2C2%29%2C8%29%3A%28%281%2C2%29%2C8%29-%28%282%2C2%29%2C4%2C8%29%3A%28%281%2C2%29%2C4%2C16%29-same-0-mk_nk_mn&amp;embed=1" title="Live example: gemm" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a K loop, rule [5]

Same TiledMMA; A `((2,2,2),4,2)`, B `((2,2),8,2)`, highlight K = 1 [Open ↗](../../?key=gemm-f16bf16-half_t-half_t-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-%28%282%2C2%2C2%29%2C4%2C2%29%3A%28%281%2C2%2C4%29%2C16%2C8%29-%28%282%2C2%29%2C8%2C2%29%3A%28%281%2C2%29%2C8%2C4%29-%28%282%2C2%29%2C4%2C8%29%3A%28%281%2C2%29%2C4%2C16%29-same-1-mk_nk_mn)

A is 4×2 and B is 8×2. Column 1 of each is colored and column 0 is gray: those
blocks update every C/D cell at this step, and each C/D cell accumulates 2
products. The final matmul is `(128, 32) @ (32, 128) = (128, 128)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=gemm-f16bf16-half_t-half_t-16-%282%2C2%2C1%29-%2832%2C32%2C16%29-%28%282%2C2%2C2%29%2C4%2C2%29%3A%28%281%2C2%2C4%29%2C16%2C8%29-%28%282%2C2%29%2C8%2C2%29%3A%28%281%2C2%29%2C8%2C4%29-%28%282%2C2%29%2C4%2C8%29%3A%28%281%2C2%29%2C4%2C16%29-same-1-mk_nk_mn&amp;embed=1" title="Live example: gemm" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: WGMMA with shared-memory A and B

Two warpgroups `(2,1,1)`; A and B are descriptor tensors `(1,2,4)` from
make_fragment, C `((2,2,8),2,2):((1,2,4),32,64)` [Open ↗](../../?key=gemm-wg_f16bf16-half_t-float-16-%282%2C1%2C1%29-na-%281%2C2%2C4%29%3A%280%2C1024%2C2%29-%281%2C2%2C4%29%3A%280%2C512%2C2%29-%28%282%2C2%2C8%29%2C2%2C2%29%3A%28%281%2C2%2C4%29%2C32%2C64%29-same-0-mk_nk_mn-64-SMEM-K-K-half_t)

A and B carry **SMEM** badges and have V = 1 (one descriptor per block). Rule
[5] applies with M = 2, N = 2, K = 4, for a `(256, 64) @ (64, 128) = (256, 128)`
matmul.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=gemm-wg_f16bf16-half_t-float-16-%282%2C1%2C1%29-na-%281%2C2%2C4%29%3A%280%2C1024%2C2%29-%281%2C2%2C4%29%3A%280%2C512%2C2%29-%28%282%2C2%2C8%29%2C2%2C2%29%3A%28%281%2C2%2C4%29%2C32%2C64%29-same-0-mk_nk_mn-64-SMEM-K-K-half_t&amp;embed=1" title="Live example: gemm" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- The grids show coverage, not the order the compiler issues instructions in.

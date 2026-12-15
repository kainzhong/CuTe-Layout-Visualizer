---
title: partition_A / B / C
parent: MMA
nav_order: 3
---

# partition_A / B / C

`tiled_mma.get_slice(t).partition_A(gA)` (and `_B`, `_C`): see what one thread
of a TiledMMA gets from a whole operand tensor. Use it to read the
`(V, RestM, RestK, …)` layout a kernel passes to `cute.gemm`.

## What you see

The same three levels as [partition_S / D](../copy/partition_sd.md), with the
same meanings. Their blue headers are mode 0, modes 1–2 and modes 3+ of the
returned layout, and concatenate back to it.

1. **One block.** The region one Rest position covers, drawn as on
   [make_tiled_mma](make_tiled_mma.md) with `T#V#` labels. With a thread id
   set, only that thread's cells are colored and labeled; its `V` numbers are
   the indices into mode 0. Clear the id to see every thread.
2. **The block over the operand's plane** (M×K for A, N×K for B, M×N for C).
   One cell per Rest position, labeled `(i,j)` and, on the second line, the
   tensor coordinate where that block starts (**value** shows its offset
   instead).
3. **The plane over the whole tensor.** One cell per index of the modes past the
   operand's two axes, such as a k-tile loop. Hidden when there are none.

The text box below the buttons prints the full `partition_A/B/C` layout.
**make_fragment** opens a slice of it (by default, index 0 of every mode past
the third) in [make_fragment_A / B / C](make_fragment_abc.md).

## Example: A over a 2×3 tiling

Four warps `(2,2,1)` of m16n8k16, thread 5, A tensor `(64,48):(48,1)` [Open ↗](../../?key=partition_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-na-5-%2864%2C48%29%3A%2848%2C1%29-na)

- Result: `partition_A = ((2,2,2),2,3):((1,384,8),1536,16)`.
- Grid 1 is a 32×16 block. T5's eight values sit in rows 1 and 9, columns 2,
  3, 10, 11: row 1 reads `T5V0 T5V1 … T5V4 T5V5`.
- Grid 2 is 2×3. Cell `(1,0)` starts at `(32,0)` and `(0,2)` at `(0,32)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=partition_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-na-5-%2864%2C48%29%3A%2848%2C1%29-na&amp;embed=1" title="Live example: partition_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: how permutation_mnk folds into Rest

`permutation_mnk` does not add a level. It changes how big a block is and how
the Rest modes are shaped.

- **A plain multiple**: `permutation_mnk = (64,32,32)`, A tensor
  `(128,96):(96,1)` [Open ↗](../../?key=partition_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2864%2C32%2C32%29-1-%28128%2C96%29%3A%2896%2C1%29-na).
  The TiledMMA tile is 64×32, but grid 1 is still a 32×16 block, and grid 2
  is 4×6. The warp pattern repeats inside the tile, and those repeats are part
  of Rest. The result, `((2,2,2),4,6):((1,768,8),3072,16)`, is the same as
  with no permutation.
- **A permuting layout**: `permutation_mnk = ((2,32):(32,1),32,16)`, A tensor
  `(128,48):(48,1)` [Open ↗](../../?key=partition_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%28%282%2C32%29%3A%2832%2C1%29%2C32%2C16%29-2-%28128%2C48%29%3A%2848%2C1%29-na).
  The result is `((2,2,2),(2,2),3)`: Rest M comes back nested as
  `(repeat inside the tile, tiles across the tensor)`. Grid 1's header says the
  block is *interleaved*: its 32 rows are spread over 48 of the tensor's.
  In grid 2, cells `(1,0)` and `(2,0)` start at `(16,0)` and `(64,0)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=partition_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2864%2C32%2C32%29-1-%28128%2C96%29%3A%2896%2C1%29-na&amp;embed=1" data-label="A plain multiple" title="Live example: partition_A / B / C: A plain multiple" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=partition_abc-A-f16bf16-half_t-float-16-%282%2C2%2C1%29-%28%282%2C32%29%3A%2832%2C1%29%2C32%2C16%29-2-%28128%2C48%29%3A%2848%2C1%29-na&amp;embed=1" data-label="A permuting layout" title="Live example: partition_A / B / C: A permuting layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: WGMMA shared-memory A

Two warpgroups `(2,1,1)`, SMEM A, tensor `(128,32,2):(32,1,4096)` [Open ↗](../../?key=partition_abc-A-wg_f16bf16-half_t-float-16-%282%2C1%2C1%29-na-5-%28128%2C32%2C2%29%3A%2832%2C1%2C4096%29-na-64-SMEM-K-K-half_t)

Grid 1 is a uniform 128×16 block. Mode 0 of `((64,16),1,2,2):((32,1),0,16,4096)`
is the whole 64×16 atom block, which every thread of the warpgroup addresses
through a descriptor. Grid 2 is 1×2 (K), and grid 3 is the trailing mode of 2.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=partition_abc-A-wg_f16bf16-half_t-float-16-%282%2C1%2C1%29-na-5-%28128%2C32%2C2%29%3A%2832%2C1%2C4096%29-na-64-SMEM-K-K-half_t&amp;embed=1" title="Live example: partition_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- The tensor is not pre-divided: pass the whole `(M, K)` operand, optionally
  with extra modes such as a k-tile loop. `permutation_mnk`'s tile, not the
  block, is what must divide it.

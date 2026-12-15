---
title: make_tiled_tma_atom
parent: Copy
nav_order: 7
---

# make_tiled_tma_atom

`cpasync.make_tiled_tma_atom(op, gmem_tensor, smem_layout, cta_tiler)`: see
the TMA box CuTe infers for one CTA tile, where each element lands in shared
memory, and the coordinate tensor it returns. Use it to check a TMA load or
store before writing the kernel.

## What you see

TMA has no per-thread view. One thread issues the instruction with a
coordinate, so there is no TV grid here.

**CTA tile, colored by TMA box.** Two panes, **SRC → DST**: GMEM → SMEM for the
load, SMEM → GMEM for the store.

- The **GMEM pane** is the tile at coordinate `(0,0)`. Rows are mode 0 and
  columns mode 1 of the tensor.
- The **SMEM pane** draws the same elements laid out by `smem_layout` without
  the swizzle.
- Every cell is labeled with its GMEM coordinate `(i, j)` in both panes, so
  finding the same tuple twice shows where an element is read and where it is
  written.
- The **value** toggle adds the GMEM offset from the tensor base, and on SMEM
  the offset with the swizzle applied. To see what the swizzle does, turn on
  **value** and read the SMEM offsets. The SMEM header says how many cells the
  swizzle **moves**. `0 cells` means the tile is too small to reach the
  swizzle's bits, so it has no effect.
- Color is the row of the box: one band of color is one contiguous run the TMA
  unit fetches. When the tile needs several instructions, later ones are
  darker.

The title gives the box, bytes per instruction, and the instruction count. The
box is inferred from `smem_layout` and `cta_tiler`, never given.

**TMA tensor (GMEM).** The second return value: the tensor's shape with
scaled-basis strides (see [Layout](../basics/layout.md#example-coordinate-tma-layouts)).
Each cell shows the TMA coordinate for that GMEM element, not an address.
For a K-major tensor the strides are `(1@1,1@0)`, so cell `(i, j)` shows
`(j, i)`: TMA's dimension 0 is the contiguous one. A rank-3+ tensor is drawn as
its slice at index 0 of the extra modes.

**TMA descriptor.** Folded by default. It lists the `cuTensorMapEncodeTiled`
arguments (`globalDim`, `globalStrides` in bytes, `boxDim`, swizzle) and every
hardware constraint the input breaks. CuTe checks these with host `assert`s
that a release build removes. The amber warning above **Render** counts any
violations, so you do not need to open the panel to see that there are some.

The result box under `cta_tiler` prints the derivation (`sidx2gmode`, the box,
`num_bits_per_tma`) and the swizzle in both forms: bytes, as CuTe prints it,
and elements, as the [Swizzle](../basics/swizzle.md) tab draws it.

## Example: the 128B swizzle on a small tile

`uint64_t`, GMEM `(16, 32):(32, 1)`, SMEM `(8, 16):(16, 1)`, `Sw<3,4,3>`, tiler `(8, 16)`
[Open ↗](../../?key=make_tiled_tma_atom-uint64_t-%2816%2C+32%29%3A%2832%2C+1%29-3%2C4%2C3-%288%2C+16%29%3A%2816%2C+1%29-%288%2C+16%29-tma_g2s)

Sixteen 8-byte elements make a 128 B row, so this small tile already exercises
the 128B swizzle. The box is `(16, 8)`, one instruction of 1024 B. That is 8
color bands, one per tile row. Turn on **value**:

- GMEM cell `(1,0)` is at offset 32 (the row stride).
- In SMEM, `(1,0)` is at offset 18, not 16, because the swizzle permuted it
  within its row. Row 0 is unchanged, so the header reports 112 of 128 cells
  moved.

The descriptor reads `boxDim = {16, 8, 1, 1, 1}`, and its dimension 0 is GMEM
axis 1, the contiguous one.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_tma_atom-uint64_t-%2816%2C+32%29%3A%2832%2C+1%29-3%2C4%2C3-%288%2C+16%29%3A%2816%2C+1%29-%288%2C+16%29-tma_g2s&amp;embed=1" title="Live example: make_tiled_tma_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a swizzled GEMM stage

K-major A, `half_t`, GMEM `(128, 64):(64, 1)`, SMEM `(64, 64):(64, 1)`,
`Sw<3,4,3>`, tiler `(64, 64)`
[Open ↗](../../?key=make_tiled_tma_atom-half_t-%28128%2C+64%29%3A%2864%2C+1%29-3%2C4%2C3-%2864%2C+64%29%3A%2864%2C+1%29-%2864%2C+64%29-tma_g2s)

This is a 64×64 stage built from `GMMA::Layout_K_SW128_Atom<half_t>`: each row
is 64 × 2 B = 128 B, exactly the swizzle width. One instruction moves the whole
8 KB stage (box `(64, 64)`).

With **value** on, SMEM row 1 starts with `(1,0)` at 72 and `(1,8)` at 64: the
16-byte chunks of the row are swapped in pairs. Row 0 and row 8 are unchanged,
since the pattern repeats every 8 rows. The header reports 3584 of 4096 cells
moved. The TMA tensor is `(128,64):(1@1,1@0)`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_tma_atom-half_t-%28128%2C+64%29%3A%2864%2C+1%29-3%2C4%2C3-%2864%2C+64%29%3A%2864%2C+1%29-%2864%2C+64%29-tma_g2s&amp;embed=1" title="Live example: make_tiled_tma_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- Under a swizzle, a box row must be exactly as wide as the swizzle. A wider
  tile row is cut into several instructions: with `float` and an `(8, 64)` tile
  the box becomes `(32, 1)` and the tile takes 16 instructions
  [Open ↗](../../?key=make_tiled_tma_atom-float-%2832%2C+64%29%3A%2864%2C+1%29-3%2C4%2C3-%288%2C+64%29%3A%2864%2C+1%29-%288%2C+64%29-tma_g2s).
- A violation in the descriptor panel still draws, because CuTeDSL builds the
  atom anyway. Some violations are rules only the GPU enforces, such as each
  instruction's SMEM destination being 128 B aligned. The kernel would fail at
  run time.
- To split the tile into per-instruction pieces, see
  [tma_partition](tma_partition.md).

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_tma_atom-float-%2832%2C+64%29%3A%2864%2C+1%29-3%2C4%2C3-%288%2C+64%29%3A%2864%2C+1%29-%288%2C+64%29-tma_g2s&amp;embed=1" title="Live example: make_tiled_tma_atom" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

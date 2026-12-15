---
title: make_smem_layout_a / b / epi
parent: Utility
nav_order: 1
---

# make_smem_layout_a / b / epi

`cutlass.utils.hopper_helpers.make_smem_layout_a`, `_b` and `_epi` return the
staged, swizzled shared-memory layout that a Hopper GEMM uses for its A and B
tiles or its epilogue tile. Use these three tabs to see what the helper returns
for a given tile, dtype and major mode.

## What you see

The result box prints `Returned layout = Sw<B,M,S> o <layout>`, as CuTeDSL
returns it, followed by the major mode and the element count. The swizzle is
measured in **bytes**: kernels attach it to the SMEM pointer, which swizzles byte
addresses. The box also gives it in element units, which is what the grid draws:
`Sw<3,4,3>` is `Sw<3,3,3>` for a 16-bit type and `Sw<3,2,3>` for a 32-bit one.

`LayoutEnum.ROW_MAJOR` gives a K-major A or B
(N-major for epi). `COL_MAJOR` gives an M-major A or epi, or an N-major B. A uses the `(M, K)`
plane of `mma_tiler_mnk` and B uses `(N, K)`. The helper picks the widest swizzle
(128B, 64B or 32B) whose width divides the major extent in bytes, and falls back to
no swizzle (`Sw<0,4,3>`).

The grid draws one stage. Rows are mode 0 (M or N), and columns are mode 1 (K, or
N for epi). **Stage / flattened remaining-mode index** selects the stage. Each
cell's value is the element's physical offset in SMEM: the base layout at that
coordinate, plus the stage's offset, with the swizzle applied as the hardware
applies it. **index** and **coord** describe the
stage's own grid. Gray shades repeat every 8 offsets. An amber warning means CuTeDSL
rounded the shape up to whole swizzle atoms, so the layout includes padding.

## Example: K-major A, 128B swizzle

A: `ROW_MAJOR`, `(16,16,64)`, `half_t`, 2 stages [Open ↗](../../?key=make_smem_layout_a-hopper-ROW_MAJOR-%2816%2C16%2C64%29-half_t-2)

The result is `Sw<3,4,3> o ((8,2),(64,1),(1,2)):((64,512),(1,0),(0,1024))`, K-major,
2048 elements. The grid is 16×64 (M × K), and one row is 128 bytes. The
swizzle permutes the row's eight 16-byte chunks (8 `half_t` each): row `r` puts
chunk `c` at chunk position `c XOR r`.

- Row 0 holds 0–63 in order.
- Row 1 swaps neighboring chunks: columns 0–7 hold 72–79, and columns 8–15 hold
  64–71.
- Row 2 swaps pairs of chunks: it starts at 144.
- Row 8 starts at 512, in order again: rows 8–15 are a second 8-row atom with
  the same pattern.

Each column of eight rows therefore covers all eight chunk positions, so eight
threads reading down a column touch different banks. Set the stage to 1 and
every cell grows by 1024.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_smem_layout_a-hopper-ROW_MAJOR-%2816%2C16%2C64%29-half_t-2&amp;embed=1" title="Live example: make_smem_layout_a / b / epi" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: M-major epilogue, 64B swizzle

epi: `COL_MAJOR`, `(32,16)`, `half_t`, 1 stage [Open ↗](../../?key=make_smem_layout_epi-hopper-COL_MAJOR-%2832%2C16%29-half_t-1)

The result is `Sw<2,4,3> o ((32,1),(8,2),(1,1)):((1,0),(32,256),(0,0))`,
M-major, 512 elements; in `half_t` elements the swizzle is `Sw<2,3,3>`. Offsets
now run down the columns: column 0 is 0–31. A 32-element column is 64 bytes, so
the 64B swizzle is chosen. Row 0 reads `0 32 72 104 144 176 216 248 256 288 …`:
columns 0–1 are unswizzled, columns 2–3 are XORed with 8, 4–5 with 16, and 6–7
with 24. Columns 8–15 repeat the pattern 256 elements later.

The optional `smem_trg_shape` and `smem_order` override the staged shape and
the order in which atoms are tiled.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_smem_layout_epi-hopper-COL_MAJOR-%2832%2C16%29-half_t-1&amp;embed=1" title="Live example: make_smem_layout_a / b / epi" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- `cute.crd2idx(coord, layout)` on the returned layout applies `Sw<3,4,3>` to
  element offsets and gives different numbers. The grid shows where data lands
  once the swizzle is on the SMEM pointer, which is how kernels use it.
  `Sw<3,4,3>` is the 128B swizzle for every dtype;
  [make_tiled_tma_atom](../copy/make_tiled_tma_atom.md) converts it the same way.
- Only Hopper (SM90) is available. Blackwell's helpers take different arguments
  and are disabled until they are validated on hardware.

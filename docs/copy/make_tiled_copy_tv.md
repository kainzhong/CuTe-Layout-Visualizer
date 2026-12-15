---
title: make_tiled_copy_tv
parent: Copy
nav_order: 3
---

# make_tiled_copy_tv

`cute.make_tiled_copy_tv(atom, thr_layout, val_layout)`: build a TiledCopy from a
thread layout and a per-thread value layout. Use it to see how a `thr × val`
pair, the form most kernels write, turns into the `layout_tv` and `Tiler_MN`
that [make_tiled_copy](make_tiled_copy.md) takes directly.

## What you see

The tab computes:

- `layout_mn = raked_product(thr_layout, val_layout)`, the `(M, N)` tile, with each cell holding a
  flat thread/value index;
- `Tiler_MN = product_each(shape(layout_mn))`;
- `layout_tv = right_inverse(layout_mn)`, reshaped to (threads, values).

It then draws exactly what make_tiled_copy draws for those two values, so read
the picture as described on [that page](make_tiled_copy.md#what-you-see): an
atom strip on top, then one tile whose cells show the owning thread and value.
The result box prints all three derived layouts and repeats `layout_tv` and
`Tiler_MN` in a form you can paste into the make_tiled_copy tab.

`thr_layout` maps an `(m, n)` position in the thread grid to a thread id, and
`val_layout` does the same for one thread's values. The thread grid repeats the
value block: thread `t` owns a `val_layout`-shaped block of cells, and the blocks
are laid out by `thr_layout`. Both layouts must be compact; otherwise threads
would overlap, and the tab reports an error.

## Example: the sgemm_sm80 GMEM copy

`cpasync.CopyG2SOp`, `half_t`, 128 bits; `thr_layout = (16,8):(8,1)`,
`val_layout = (1,8):(1,1)`
[Open ↗](../../?key=make_tiled_copy_tv-cpasync-128-half_t-%2816%2C8%29%3A%288%2C1%29-%281%2C8%29%3A%281%2C1%29)

128 threads in a 16×8 grid, numbered along rows (stride 8 down, 1 across), each
owning a 1×8 strip. The tile is therefore 16 × 64:

- Row 0 is `T0/V0 … T0/V7`, then `T1/V0 … T1/V7` from column 8, and so on;
  row 1 starts with `T8`.
- The derived `layout_tv` is `((8,16),8):((128,1),16)` with `Tiler_MN = (16, 64)`.
  These are make_tiled_copy's default inputs, so both tabs draw the same tile.
- `FrgV = 8, FrgX = 1`: one 128-bit `cp.async` per thread, and the ✓ line says
  its 8 values are adjacent along N, as the instruction requires for a row-major
  tensor.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_copy_tv-cpasync-128-half_t-%2816%2C8%29%3A%288%2C1%29-%281%2C8%29%3A%281%2C1%29&amp;embed=1" title="Live example: make_tiled_copy_tv" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A 2-D `val_layout` such as `(2,4)` is valid only with a narrow atom, because each
  thread then issues several instructions. With a 128-bit atom, the vectorization
  check fails. The "val 2x4" presets show both cases.
- The same tab takes ldmatrix / stmatrix atoms; the panes then split into address
  and register sides, as on [make_tiled_copy](make_tiled_copy.md).
- Whether the result is coalesced or bank-conflict free depends on the tensor,
  not the TiledCopy: check that in [TV Layout](../basics/tv.md).

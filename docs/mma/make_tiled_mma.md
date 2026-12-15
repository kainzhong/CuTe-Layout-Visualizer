---
title: make_tiled_mma
parent: MMA
nav_order: 2
---

# make_tiled_mma

`cute.make_tiled_mma(atom, atom_layout_mnk, permutation_mnk)`: replicate one MMA
atom across warps (or warpgroups) and see the tile the TiledMMA covers. Use it
to check which warp computes which part of C and which parts of A and B it reads.

## What you see

Two rows of A / B / C grids, laid out as on [make_mma_atom](make_mma_atom.md):

- **Top row, "MMA Atom × atom_layout_mnk"**: the atom replicated by
  `atom_layout_mnk` only. Each warp covers one atom-sized area, and the tile
  grows to `(M_atom·aM, N_atom·aN, K_atom·aK)`.
- **Bottom row, "TiledMMA, after permutation_mnk"**: the same warps over the
  tile `permutation_mnk` names. If that tile is larger than the top row's, the
  warp pattern **repeats**. Red lines mark where the copies meet. The first copy
  is in color; the repeats are gray but keep their labels. With no permutation
  the two rows are identical.

**Cell labels** pick the unit:

- **Show Warps** (the default for warp MMA) names the warps that touch a cell, one per
  line. Several names in one A or B cell are a **broadcast**: A is read by every
  warp along N, B by every warp along M. Several names in a C cell are
  warps along K, each holding a **partial sum** of that cell. make_tiled_mma does
  not reduce them.
- **Show TVs** labels each cell `T#V#` as on make_mma_atom, with thread ids
  numbered across the whole TiledMMA (warp `w` is threads `32w … 32w+31`).
- **Show Warp Groups** (WGMMA only, and its default) labels cells `WG0`, `WG1`, …

The focus box takes a warp, thread or warpgroup id, matching the label mode.
Only that unit's cells stay in color; every other cell goes gray and blank.
WGMMA shared-memory operands stay uniform green in every mode.

The text box prints `Thr Layout VMNK`, the tile shape, and each operand's
`tv_layout` with its `Rest` shape (how many repeats the permutation adds).

## Example: four warps and a larger tile

Atom `MmaF16BF16Op(half_t, float, (16,8,16))`, `atom_layout_mnk = (2,2,1)`,
`permutation_mnk = (64,32,16)` [Open ↗](../../?key=make_tiled_mma-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2864%2C32%2C16%29)

- Top row: C is 32×16. `(2,2,1)` is column-major, so W0 and W1 stack along M
  and W2, W3 sit beside them along N. Rows 0–15 of C read `W0` in
  columns 0–7 and `W2` in columns 8–15.
- Every A cell in rows 0–15 lists `W0` and `W2`: both N-warps read the same
  rows of A. Every B cell in rows 0–7 lists `W0` and `W1`.
- Bottom row: C grows to 64×32, titled `Rest 2×2`, and A to 64×16 with
  `Rest 2×1`. The 32×16 warp pattern repeats once down and once across. Switch
  to **Show TVs**: C cell (0,0) is `T0V0`, (32,0) is `T0V4` and (0,16) is
  `T0V8`. The permutation gives each thread more values, not more threads.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_mma-f16bf16-half_t-float-16-%282%2C2%2C1%29-%2864%2C32%2C16%29&amp;embed=1" title="Live example: make_tiled_mma" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: warps along K

`atom_layout_mnk = (2,2,2)` [Open ↗](../../?key=make_tiled_mma-f16bf16-half_t-float-16-%282%2C2%2C2%29-na)

C stays 32×16, but every C cell now lists two warps, such as `W0` and `W4`:
the two K-warps accumulate partial sums of the same element. A grows to 32×32
and B to 16×32: K columns 0–15 belong to warps 0–3 (A cell (0,0) lists `W0`,
`W2`) and columns 16–31 to warps 4–7 (A cell (0,16) lists `W4`, `W6`).

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_mma-f16bf16-half_t-float-16-%282%2C2%2C2%29-na&amp;embed=1" title="Live example: make_tiled_mma" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: two WGMMA warpgroups

`warpgroup.MmaF16BF16Op` 64×64×16, SMEM A and B, `atom_layout_mnk = (2,1,1)` [Open ↗](../../?key=make_tiled_mma-wg_f16bf16-half_t-float-16-%282%2C1%2C1%29-na-64-SMEM-K-K-half_t)

256 threads in two warpgroups. C is 128×64: rows 0–63 read `WG0`, rows 64–127
`WG1`. In **Show Warps**, each 16-row strip is one warp, `W0` to `W7`. A
(128×16) and B (64×16) are uniform shared-memory tiles; B's description notes
that both warpgroups read it.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tiled_mma-wg_f16bf16-half_t-float-16-%282%2C1%2C1%29-na-64-SMEM-K-K-half_t&amp;embed=1" title="Live example: make_tiled_mma" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

---
title: make_fragment_A / B / C
parent: MMA
nav_order: 5
---

# make_fragment_A / B / C

`MmaAtom.make_fragment_A(partition)` (and `_B`, `_C`): the register fragment
CuTe allocates for an already partitioned operand. Use it to see how a thread's
values pack into 32-bit registers, or, for a WGMMA shared-memory operand, which
descriptors the fragment holds.

## What you see

The input is the exact layout `partition_A/B/C` returned (mode 0 is the atom's
values, then the Rest modes). The text box prints the fragment layout and the
register count.

For a register fragment, the grid has **one cell per scalar value**:

- **Each outlined, colored block is one Rest position**, with the same color
  and `(i,j)` label as grid 2 of [partition_A / B / C](partition_abc.md).
- **Rows** run through the atom's values, then the first Rest mode; **columns**
  are the later Rest modes.
- **Each cell** shows its block `(i,j)`, `T#V#` (value `V#` of mode 0 for the
  thread in **Thread ID**), and `R#`, the 32-bit register word that holds it.
  A repeated `R#` means several values share a word: two `half_t` or four FP8
  values per register, one `float`.

The **value / index / coord** toggles add lines, and may all be off:
**value** adds `@n`, the value's offset in the partitioned tensor you passed in;
**index** adds its flat index in the fragment; **coord** adds its fragment
coordinate, such as `crd=((0,1,0),0,0)`.

These are logical labels: they show where a value lives, not its runtime
contents or the compiler's final register allocation. The partition layout is
the same for every thread, so **Thread ID** only changes the `T#` label.

## Example: A from partition_A

The first [partition_A example](partition_abc.md)'s result,
`((2,2,2),2,3):((1,384,8),1536,16)`, thread 5 [Open ↗](../../?key=make_fragment_abc-A-f16bf16-half_t-float-16-%28%282%2C2%2C2%29%2C2%2C3%29%3A%28%281%2C384%2C8%29%2C1536%2C16%29-5)

- `make_fragment_A = ((2,2,2),2,3):((1,2,4),24,8)`: 48 `half_t` values in 24
  registers.
- The grid is 16 rows (8 values × 2 Rest M) by 3 columns (Rest K). The top
  cell is `(0,0) T5V0 R0`, and the one below it `T5V1 R0`: both halves of `R0`.
- Block `(0,1)` holds `R4`–`R7` and block `(1,0)` holds `R12`–`R15`,
  following the fragment strides 8 and 24 (in scalars, two per register).

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_fragment_abc-A-f16bf16-half_t-float-16-%28%282%2C2%2C2%29%2C2%2C3%29%3A%28%281%2C384%2C8%29%2C1536%2C16%29-5&amp;embed=1" title="Live example: make_fragment_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: WGMMA shared-memory A

`((64,16),2,4):((64,1),4096,16)` with SMEM A [Open ↗](../../?key=make_fragment_abc-A-wg_f16bf16-half_t-float-16-%28%2864%2C16%29%2C2%2C4%29%3A%28%2864%2C1%29%2C4096%2C16%29-0-64-SMEM-K-K-half_t)

The fragment is `(1,2,4):(0,512,2)`, a tensor of 8 descriptors with an **SMEM**
badge. The grid has one cell per Rest position instead of per value. Each cell
shows `desc +n`, its descriptor offset in 128-bit units (8 `half_t`). Turn on
**value** to add `@`, the first SMEM element of its 64×16 block: cell `(0,1)` is
`desc +2` and `@16`.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_fragment_abc-A-wg_f16bf16-half_t-float-16-%28%2864%2C16%29%2C2%2C4%29%3A%28%2864%2C1%29%2C4096%2C16%29-0-64-SMEM-K-K-half_t&amp;embed=1" title="Live example: make_fragment_A / B / C" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

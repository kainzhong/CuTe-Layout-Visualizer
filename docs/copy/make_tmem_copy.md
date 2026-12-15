---
title: make_tmem_copy
parent: Copy
nav_order: 5
---

# make_tmem_copy

`tcgen05.make_tmem_copy(atom, tmem_tensor)`: the 128-thread TiledCopy that
moves a Blackwell TMEM tensor, usually an MMA accumulator, to or from registers.
Use it to see which thread receives which accumulator element, and whether every
warp stays inside its own TMEM lanes.

## What you see

- **Copy_Atom strip** (top): one warp's instruction, drawn exactly as in
  [make_copy_atom](make_copy_atom.md#example-tcgen05-tmem-load): a TMEM block
  labeled lane / column, and the RMEM thread map.
- **TiledCopy over the TMEM tensor**: the whole tensor twice, rows by columns as
  you wrote it. A load reads **TMEM → RMEM**; a store reverses the panes.
  - **TMEM pane**: each cell shows the TMEM lane `l<n>` and 32-bit column
    `c<n>` its address names (`c<col>.<e>` for 16- and 8-bit dtypes). The
    shading says which warp moves the cell: warps 0–3 run from the lightest to
    the deepest violet. Thick purple lines mark the boundaries between lane
    quarters (lanes 0–31, 32–63, ...).
  - **RMEM pane**: the same cells, labeled `T<t>` / `V<v>` and colored by thread:
    the register slot `v` of thread `t` that holds the element.
- **The lane-quarter rule.** Warp `w` can only reach TMEM lanes
  `32·(w mod 4) … 32·(w mod 4)+31`. So in a correct copy the shading changes
  exactly at the purple lines. A **red edge** marks a cell that CuTe also hands
  to a warp outside that warp's quarter.

The **value** toggle adds the other pane's label to each cell; **index** and
**coord** add the flat index and the tensor coordinate. **Highlight warp** and
**Highlight thread** gray out everything else; a highlighted thread also gets a
text panel listing the TMEM lanes it reads and its register coordinates. The
result box prints CuTe's `Tiler MN` and TV layouts, and the rows each warp covers.

## Example: the accumulator read

`tcgen05.Ld32x32bOp.x8`, `float`, `tmem_tensor = (128,32):(65536,1)`
[Open ↗](../../?key=make_tmem_copy-tmem_ld32x32b-8-float-%28128%2C32%29%3A%2865536%2C1%29)

The tensor is 128 lanes × 32 `float` columns. 65536 is one TMEM lane for 32-bit
data. In the TMEM pane, row `m` is lane `m`: cell `(0,0)` reads `l0 c0`. The
four warp shades change at rows 32, 64 and 96, exactly at the purple lines. In
the RMEM pane, row `m` belongs to thread `m` (`T0/V0 … T0/V31` across row 0,
`T32` on row 32). The title reads "4 warps × 4 instructions each": 32 columns
divided by the 8 columns of an `.x8` instruction.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tmem_copy-tmem_ld32x32b-8-float-%28128%2C32%29%3A%2865536%2C1%29&amp;embed=1" title="Live example: make_tmem_copy" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a 64-row tensor

`tcgen05.Ld32x32bOp.x4`, `float`, `tmem_tensor = (64,16):(65536,1)`
[Open ↗](../../?key=make_tmem_copy-tmem_ld32x32b-4-float-%2864%2C16%29%3A%2865536%2C1%29)

Only two lane quarters hold data, so the purple line is at row 32 and the result
box reports "warp 2: 0–31 (outside its lanes); warp 3: 32–63 (outside its
lanes)". CuTe maps the missing warps onto existing rows, so every cell gets a red
edge. Set **Highlight warp** to 2 to see `T64 … T95` labeling rows 0–31. The amber
warning explains the consequence: on hardware, warps 2 and 3 would touch TMEM
lanes 64–127, outside this tensor. Run such a copy on warps 0 and 1 only.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=make_tmem_copy-tmem_ld32x32b-4-float-%2864%2C16%29%3A%2865536%2C1%29&amp;embed=1" title="Live example: make_tmem_copy" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- The tensor is in TMEM address units: one lane is `2^21 / bits` elements (65536
  for 32-bit, 131072 for 16-bit). A 16-bit tensor with stride 65536 is a common
  mistake, and the error names the right stride.
- The 16-lane shapes (`16x64b`, `16x128b`, `16x256b`, `16x32bx2`) let several
  threads share a lane. In the `Ld16x256b.x1` preset, highlighting thread 0
  shows that it reads lanes 0, 8, 16 and 24.
- TMEM capacity is 128 lanes × 512 32-bit columns; a larger tensor is rejected
  even though CuTe would build the copy.

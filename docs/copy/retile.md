---
title: retile
parent: Copy
nav_order: 6
---

# retile

`tiled_copy.retile(tensor)`: view an existing register fragment, typically one
from `make_fragment_A/B/C`, in the grouping a TiledCopy's `cute.copy` expects. Use
it to see which registers each copy instruction will fill. Nothing is allocated or
moved; retile only re-indexes the same registers.

## What you see

Two RMEM panes for one thread: **Input RMEM fragment** (the layout you gave)
and **Retiled register view** (`retile(input)`). The layout is printed above each
pane. Both are drawn like [make_fragment_A / B / C](../mma/make_fragment_abc.md):

- **Rows** run through the value mode (mode 0) within each block of the first
  Rest mode (mode 1). **Columns** are the remaining modes.
- Each **outlined, colored block** is one Rest position: one group of values that
  one copy iteration handles. Its label `(i,j)` is the Rest coordinate.
- Inside a block, `T0V3` is value 3 of the chosen thread, and `R5` is the logical
  32-bit word holding it. Two 16-bit values share each `R#`.

**`R#` is the identity to follow.** The two panes hold the same words, so find
an `R#` in the input and look for it on the right to see where the retiled view
puts it. Colors are assigned per pane, so the same register can change color
when its group changes. As on make_fragment, the **value / index / coord**
toggles add each value's offset in the pane's layout (`@n`), its flat index and
its coordinate. The result box prints `retile(input)`, the copy grouping,
and how many values were gathered from other operand modes.

The TiledCopy enters only through its tiled TV layout, `Tiler_MN` and the atom's
values per thread. **Decode from Pasteboard** fills them from a make_tiled_copy*
URL, and the fragment from a make_fragment URL.

## Example: ldmatrix gathers B values across MMA positions

TV layout `((4,8,2,2),((2,2),(2,1))):((64,1,0,8),((32,256),(16,0)))`,
`Tiler_MN = (32,16)`, 8 atom values, `half_t`, fragment `((2,2),8,2):((1,2),8,4)`
[Open ↗](../../?key=retile-%28%284%2C8%2C2%2C2%29%2C%28%282%2C2%29%2C%282%2C1%29%29%29%3A%28%2864%2C1%2C0%2C8%29%2C%28%2832%2C256%29%2C%2816%2C0%29%29%29-%2832%2C16%29-8-half_t-%28%282%2C2%29%2C8%2C2%29%3A%28%281%2C2%29%2C8%2C4%29-0)

- **Input**: the MMA B fragment has 4 values per block (`V0…V3`, words `R0 R1` in
  block `(0,0)`, `R4 R5` in block `(1,0)`), 8 × 2 blocks.
- **Retiled** `(((4,2),1),4,2):(((1,8),0),16,4)`: blocks of 8 values, because an
  `ldmatrix.x4` fills 8 `half_t` per thread. Block `(0,0)` is `R0 R1` followed
  by `R4 R5`, the input's blocks `(0,0)` and `(1,0)` merged into one copy.
- The result box shows the gather: values taken from operand modes
  `((1,1,2),(1,1,1))`, a factor of 2 in the tile's first mode (N for this B
  operand).

For comparison, the A-operand preset (fragment `((2,2,2),4,2)`, 8 atom values)
[Open ↗](../../?key=retile-%28%284%2C8%2C2%2C2%29%2C%28%282%2C2%2C2%29%2C%281%2C1%29%29%29%3A%28%2864%2C1%2C16%2C0%29%2C%28%2832%2C8%2C256%29%2C%280%2C0%29%29%29-%2832%2C16%29-8-half_t-%28%282%2C2%2C2%29%2C4%2C2%29%3A%28%281%2C2%2C4%29%2C16%2C8%29-0)
draws two identical panes. The fragment's 8 values already form one copy, so
retile only reshapes the value mode to `(8,1)`. That matters because `cute.copy`
accepts a value mode of rank at most 2, and `(2,2,2)` has rank 3.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=retile-%28%284%2C8%2C2%2C2%29%2C%28%282%2C2%29%2C%282%2C1%29%29%29%3A%28%2864%2C1%2C0%2C8%29%2C%28%2832%2C256%29%2C%2816%2C0%29%29%29-%2832%2C16%29-8-half_t-%28%282%2C2%29%2C8%2C2%29%3A%28%281%2C2%29%2C8%2C4%29-0&amp;embed=1" data-label="B operand" title="Live example: retile" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=retile-%28%284%2C8%2C2%2C2%29%2C%28%282%2C2%2C2%29%2C%281%2C1%29%29%29%3A%28%2864%2C1%2C16%2C0%29%2C%28%2832%2C8%2C256%29%2C%280%2C0%29%29%29-%2832%2C16%29-8-half_t-%28%282%2C2%2C2%29%2C4%2C2%29%3A%28%281%2C2%2C4%29%2C16%2C8%29-0&amp;embed=1" data-label="A operand" title="Live example: retile" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- An input that does not split evenly into the copy's groups is an error.
- `R#` numbers are logical words, not the registers the compiler assigns.

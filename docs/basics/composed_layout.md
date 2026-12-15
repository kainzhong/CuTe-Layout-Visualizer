---
title: Composed Layout
parent: Basics
nav_order: 5
---

# Composed Layout

`cute.make_composed_layout(inner, offset, outer)` builds a layout that evaluates
`inner(offset + outer(coord))`. The inner transformation is a Swizzle or a
Layout. Swizzled SMEM layouts print in this form (`Sw<3,4,3> o 0 o ...`). Use this
tab to watch a coordinate pass through each stage.

## What you see

Three panes share the base (outer) layout's coordinates: rows are mode 0, columns
are the remaining modes.

1. **Base output**: `outer(coord)`.
2. **Apply Offset**: `offset + outer(coord)`.
3. **Apply Inner Transformation**: the final value, `inner(offset + outer(coord))`.

The slider above the grids shows two adjacent stages at a time: **Original →
After Offset**, or **After Offset → After Inner Transformation** (the default).
Colors are assigned per distinct value and shared by all three panes, so a value
keeps its color as it moves between panes. There are only 8 colors, so unrelated
values can share one; confirm with the labels. The result box prints the composed
layout as `inner o offset o outer` and its logical shape. Values are mapping
outputs, not data.

## Example: offset before a swizzle

`(4,4):(4,1)`, offset `0`, Swizzle `2,0,2` [Open ↗](../../?key=composed_layout-%284%252C4%29%253A%284%252C1%29-0-swizzle-2%252C0%252C2-inner)

The result is `Sw<2,0,2> o 0 o (4,4):(4,1)`. The final pane reads `0 1 2 3`,
`5 4 7 6`, `10 11 8 9`, `15 14 13 12`: each row's offsets are XORed with the row
index. Cell `(1,0)` turns 4 into 5, and 5 has the same color in every pane.

Now set the offset to `1` [Open ↗](../../?key=composed_layout-%284%252C4%29%253A%284%252C1%29-1-swizzle-2%252C0%252C2-inner).
**After Offset** shows 1–16, and the final row 0 reads `1 2 3 5`. Cell `(0,3)` is
`Sw(3 + 1) = 5`, not `Sw(3) + 1 = 4`. The offset moves the swizzle's input, so it
changes the pattern rather than shifting the output.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=composed_layout-%284%252C4%29%253A%284%252C1%29-0-swizzle-2%252C0%252C2-inner&amp;embed=1" data-label="offset 0" title="Live example: Composed Layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=composed_layout-%284%252C4%29%253A%284%252C1%29-1-swizzle-2%252C0%252C2-inner&amp;embed=1" data-label="offset 1" title="Live example: Composed Layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: coordinate layout into a row-major layout

`(3,4):(1@0,1@1)`, offset `(1,2)`, Layout `(8,8):(8,1)` [Open ↗](../../?key=composed_layout-%283%252C4%29%253A%281%25400%252C1%25401%29-%281%252C2%29-layout-%288%252C8%29%253A%288%252C1%29-inner)

The base is an identity coordinate layout, so **Base output** shows `(m,n)`.
**After Offset** shows `(m+1, n+2)`. The final pane is that coordinate's
row-major offset in an 8×8 tile: cell `(0,0)` goes `(0,0) → (1,2) → 10`, and the
rows start at 10, 18 and 26. The result is a 3×4 window at `(1,2)` of the 8×8
layout.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=composed_layout-%283%252C4%29%253A%281%25400%252C1%25401%29-%281%252C2%29-layout-%288%252C8%29%253A%288%252C1%29-inner&amp;embed=1" title="Live example: Composed Layout" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A tuple offset needs a coordinate (`k@i`) base and a Layout as the inner
  transformation. A Swizzle takes a scalar offset over an integer-strided base.

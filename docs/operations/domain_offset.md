---
title: domain_offset
parent: Layout Operations
nav_order: 11
---

# domain_offset

`cute.domain_offset(coord, tensor)`: move a tensor's base iterator to the element
at `coord`. The layout is unchanged; nothing is copied, sliced, cropped or
bounds-checked. Use it to see which elements a shifted view reaches.

## What you see

Two grids with the tensor's shape: **Original tensor** and **After
domain_offset**. Both show element offsets from the original base, as in any
[layout grid](../index.md#reading-a-layout-grid), so the shifted grid's values are
the original layout plus the new iterator. For a coordinate tensor (strides such
as `1@0`), cells show output coordinate tuples instead.

- **Color** identifies the addressed element. Every element of the shifted view
  gets a color, and an original cell that addresses the same element has the same
  color. Gray original cells are not reached by the shifted view.
- **Red row and blue column indices** on the original mark `coord`.
- **The outline** marks the selected cell in the original and `(0,0)` in the
  shifted view; both address the new base.

The result box prints the iterator arithmetic (`initial + delta = new`), the
returned tensor as `iterator o layout`, and a reminder that the layout is
unchanged.

## Example: a row-major tensor

Tensor `(3,4):(4,1)`, coord `(1,2)` [Open ↗](../../?key=domain_offset-%283%252C4%29%253A%284%252C1%29-%281%252C2%29)

The delta is `1×4 + 2×1 = 6`, so the result box reads `Iterator: 0 + 6 = 6` and
`Returned tensor = 6 o (3,4):(4,1)`. The original's cell `(1,2)` (offset 6) is
outlined, and the shifted grid's `(0,0)` shows 6 in the same color. The shifted
view is still 3×4 and runs to 17: offsets 12–17 lie past the original's last
element and have no original cell. Original offsets 0–5 are gray.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=domain_offset-%283%252C4%29%253A%284%252C1%29-%281%252C2%29&amp;embed=1" title="Live example: domain_offset" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a coordinate tensor

Tensor `(3,4):(1@0,1@1)`, coord `(1,2)` [Open ↗](../../?key=domain_offset-%283%252C4%29%253A%281%25400%252C1%25401%29-%281%252C2%29)

The iterator is the tuple `(0,0) + (1,2) = (1,2)`. The original cell `(m,n)` shows
`(m,n)`, and the shifted cell shows `(m+1,n+2)`. Only the original's 2×2 corner
`(1,2)`–`(2,3)` keeps a color; it matches the shifted view's top-left 2×2.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=domain_offset-%283%252C4%29%253A%281%25400%252C1%25401%29-%281%252C2%29&amp;embed=1" title="Live example: domain_offset" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- A tensor typed as `10 o (3,4):(4,1)` already has a base of 10, and the shift adds
  to it.
- Negative and out-of-range coordinates are allowed. With coord `(-1,0)`
  [Open ↗](../../?key=domain_offset-%283%252C4%29%253A%284%252C1%29-%28%252D1%252C0%29)
  the base becomes -4. A warning says there is no original cell to outline, and
  the shifted view's first row, -4 to -1, has no original counterpart.
- The palette has 8 colors, so on a tensor with more than 8 elements colors
  repeat. Compare cell values to confirm a match.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=domain_offset-%283%252C4%29%253A%284%252C1%29-%28%252D1%252C0%29&amp;embed=1" title="Live example: domain_offset" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

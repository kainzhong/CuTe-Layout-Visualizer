---
title: left / right_inverse
parent: Layout Operations
nav_order: 3
---

# left / right_inverse

`cute.left_inverse(f)` and `cute.right_inverse(f)`: layouts that undo `f`.
`L(f(j)) = j` for every `j < size(f)`, and `f(R(i)) = i` for every `i < size(R)`.
Use the tab to check whether the inverse CuTe returns actually means anything for
your `f`, since CuTe returns a layout either way.

## What you see

Pick **left_inverse** or **right_inverse**. Two grids:

- **f** on top, the selected inverse below. Both are drawn with mode 0 as rows
  and all remaining modes as columns, so a cell's **index** label is the
  layout's own 1-D domain index.
- **Shades link the two grids.** f's cell `j` is shaded by `j`. An inverse cell is
  shaded by its value, which is an index of f. So f's cell `j` and the inverse
  cell holding `j` have the same shade (8 shades, repeating).
- **Pale cells with faded text** are the part the identity does not constrain.
  With left_inverse, these are L's offsets that f never produces. With
  right_inverse, these are f's cells that R never returns.
- **Red outlines** on f, with left_inverse only, mark each `j` where
  `L(f(j)) ≠ j`.

The result box names f, says whether it is a bijection onto `[0, size(f))`,
injective, or neither, prints the inverse, and ends with ✓ or ✗ for the identity.
An amber warning explains a ✗.

## Example: a bijection

`f = (4,2):(2,1)`, left_inverse [Open ↗](../../?key=inverse-%284%252C2%29%253A%282%252C1%29-left)

f hits every offset 0–7 once, so `L = R = (2,4):(4,1)` and the box shows ✓.
f's cell `(0,1)` is `j = 4` and holds 1. L's cell with index 1, `(1,0)`,
holds 4, with the same shade. Switch to right_inverse: the result is the same
layout, as it must be for a bijection.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=inverse-%284%252C2%29%253A%282%252C1%29-left&amp;embed=1" title="Live example: left / right_inverse" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: a non-injective f

`f = (4,2):(1,2)` holds 0–3 in column 0 and 2–5 in column 1, so
`f(2) = f(4) = 2`.

- left_inverse [Open ↗](../../?key=inverse-%284%252C2%29%253A%281%252C2%29-left):
  CuTe returns `(2,2):(1,4)`, but no layout can send offset 2 back to both 2 and
  4. The warning says the identity fails at 4 of 8 points, and the bottom two
  rows of f (`j` = 2, 3, 6, 7) are outlined in red.
- right_inverse [Open ↗](../../?key=inverse-%284%252C2%29%253A%281%252C2%29-right):
  CuTe returns `4:1`, which only inverts offsets 0–3. The box shows
  `✗ f(R(i)) = I(i) only for i < 4, not all 8`, and f's second column is pale
  because R never returns those cells.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=inverse-%284%252C2%29%253A%281%252C2%29-left&amp;embed=1" data-label="left_inverse" title="Live example: left / right_inverse: left_inverse" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
<iframe class="viz-embed-frame" data-src="../../?key=inverse-%284%252C2%29%253A%281%252C2%29-right&amp;embed=1" data-label="right_inverse" title="Live example: left / right_inverse: right_inverse" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Notes

- right_inverse inverts only the contiguous run of offsets starting at 0. For
  `4:2`, which never produces offset 1, R is `1:0`. left_inverse is still exact
  there, and L's odd offsets are pale.
- The tab's left_inverse follows CuTe C++/CuTeDSL, not pycute. The two return
  different layouts once f is not a bijection.
- Some inputs have no left_inverse in CuTe (a negative stride, or sorted strides
  where one does not divide the next, such as `(2,2):(2,3)`). The tab shows a
  warning and no L.

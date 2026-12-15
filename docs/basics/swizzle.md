---
title: Swizzle
parent: Basics
nav_order: 3
---

# Swizzle

`Swizzle<B, M, S>` (`cute.make_swizzle(B, M, S)`) is the XOR permutation that
CuTe applies to offsets in swizzled SMEM layouts. This tab shows where it sends
each offset of a base layout.

## What the grids show

Both grids have the base layout's coordinates: rows are mode 0, columns are
mode 1.

- **Base layout** (top): each cell shows the layout's offset `a`.
- **Swizzled** (bottom): the same cell shows `a → b`, where `b` is `a` with the
  `B` bits starting at bit `M + S` XORed into the `B` bits starting at bit `M`.
- **Color is the chunk.** A chunk is a run of `2^M` offsets, and the color is
  the chunk's position within a row of `2^B` chunks: bits `M` to `M+B-1`, the
  bits the swizzle rewrites. The top grid colors `a` and the bottom grid colors
  `b`, so comparing them shows where each chunk moved. With `B > 3` the 8 colors
  repeat.

The swizzle works in the same units as the layout's offsets, which are
elements here. See [Reading a layout grid](../index.md#reading-a-layout-grid) for
the **value / index / coord** toggles.

## Example: XOR by row

`(8, 8):(8, 1)` with `3, 0, 3` [Open ↗](../../?key=swizzle-%288%2C+8%29%3A%288%2C+1%29-3%2C+0%2C+3)

With `M = 0` and `S = 3`, the row index (bits 3–5 of `a = 8m + n`) is XORed into
the column bits, so `b = 8m + (n XOR m)`. Row 0 is unchanged. Row 1 swaps
neighbors (`8 → 9`, `9 → 8`), and row 3 starts `24 → 27`. Every offset stays in
its own row. With `M = 0` a chunk is one element, so on top each column has a
single color, and below each column has all 8 colors: walking down a column
visits 8 different positions. This is how a swizzle spreads column accesses
across banks.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=swizzle-%288%2C+8%29%3A%288%2C+1%29-3%2C+0%2C+3&amp;embed=1" title="Live example: Swizzle" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

## Example: moving 8-element chunks

`(8, 32):(32, 1)` with `3, 3, 3` [Open ↗](../../?key=swizzle-%288%2C+32%29%3A%2832%2C+1%29-3%2C+3%2C+3)

With `M = 3`, the unit that moves is a run of 8 elements. For `half_t` that is
16 bytes, and `3, 3, 3` is CuTe's 128B swizzle in element units. Bits 6–8 (the pair of
rows) pick the XOR. Rows 0–1 are unchanged. In rows 2–3, neighboring chunks
swap: cell `(2,0)` shows `64 → 72` and `(2,8)` shows `72 → 64`. Cell `(4,0)`
shows `128 → 144`. On top, cell `(2,0)` has chunk 0's color; below it has chunk
1's, because offset 72 is in the second 8-element chunk of its 64-element row.
Down column 0, the top grid alternates between chunks 0 and 4. The bottom grid
shows chunks 0, 4, 1, 5, 2, 6, 3, 7: all eight positions, so eight threads
reading that column hit eight different 16-byte chunks.

<div class="viz-embed">
<iframe class="viz-embed-frame" data-src="../../?key=swizzle-%288%2C+32%29%3A%2832%2C+1%29-3%2C+3%2C+3&amp;embed=1" title="Live example: Swizzle" allow="clipboard-read; clipboard-write; fullscreen"></iframe>
</div>

---
title: Guide
nav_order: 1
---

# CuTe Layout Visualizer guide

The [visualizer](../) draws CUTLASS CuTe layouts and the operations built on
them: layout algebra, Copy atoms and TiledCopies, TMA, and warp/warpgroup MMA.
Its math is a port of CuTe/CuTeDSL, checked point by point against CuTeDSL.

Each page here covers one tab: what it is for, what the picture encodes, and an
example or two. Every example is live: press **Show Interactive Visualization**
at the end of it to open the visualizer itself inside the page, where you can
toggle labels, highlight threads, edit the inputs and press **Render**. When an
example compares several cases, buttons above the view pick which one to show.
Edits there are not saved. **Open ↗** opens the same configuration in the full
visualizer, with presets and hints, as a new tab next to any tabs you already
have open.

## Using a tab

1. Pick a scope (**BASICS**, **LAYOUT OPERATIONS**, **COPY**, **MMA**, **UTILITY**),
   then a tab.
2. Type inputs in CuTe syntax, such as `(4,8):(8,1)`, or click a **Preset**.
3. Press **Render** (or Ctrl/Cmd+Enter).
4. Press **Export URL** to copy a link to the current view. Tabs that take a
   constructed object, such as a TiledMMA, accept that link through
   **Decode from Pasteboard**; their editable fields are under the folded
   **Manual construction** section.

Open tabs and their inputs are saved in the browser. Double-click a tab label to
rename it. **Show Variable Table** keeps named layouts and objects for reuse
across tabs. It can also hold named integers: register `M = 64` there and any
layout field accepts `M` in place of a number, as in `(M,N):(1,M)`. After
changing an integer, press **Render** again to redraw with the new value.

## Reading a layout grid

A layout maps a coordinate to an offset. The grid draws that map:

- **Rows are mode 0 and columns are mode 1.** A nested mode such as `(2,4)` is
  flattened column-major (colexicographically) onto its axis, so cell `(m, n)` is
  the layout's 2-D coordinate.
- **Cell labels** follow the **value / index / coord** toggles, which combine:
  - **value**: the layout's output at that cell (the offset).
  - **index**: the cell's 1-D coordinate, `m + n·M` for an `M`-row grid.
  - **coord**: the cell's `(m, n)`.

  With several toggles on, the lines are prefixed `val=` and `idx=`.
- **Color** on a plain layout is one of 8 gray shades picked by the value
  modulo 8, so offsets 8 apart share a shade. It makes stride patterns stand out;
  read exact offsets from the labels. Operation tabs color by role instead (which tile, which thread,
  which copy); each page says how.
- **Zoom in / Zoom out** enlarges the grid. Each visualization box also has
  fullscreen and image-export buttons. In fullscreen, click the diagram to zoom
  in around that point, or press <kbd>+</kbd> / <kbd>-</kbd> to zoom in steps
  around the pointer; scroll to look around, and click again to fit it back.

## Reading a thread-value (TV) grid

Copy and MMA tabs draw who owns each element:

- A cell labeled `T5` over `V2` (or `T5V2` in register views) is value 2 of
  thread 5. The color identifies the thread. A cell with several owners lists
  each as `T5/V2`, one per line; a red outline means two active threads
  collide there.
- **Highlight thread / warp** keeps the chosen thread's or warp's cells in
  color and dims the rest.
- Gray, translucent cells belong to lanes the instruction ignores (for example,
  the address lanes `ldmatrix.x1` does not read).
- Badges on each title name the operand's memory space: **GMEM** blue,
  **SMEM** green, **RMEM** amber, **TMEM** violet. A Copy draws its
  **SRC → DST** pair side by side.

## Errors and warnings

A red error means CuTe would reject the input. An amber warning means the
picture is drawn but something is off that CuTe does not check, such as a rank-3
layout drawn as a 2-D grid, or a hardware rule that only fails at run time.

## Tabs

| Scope | Tabs |
| --- | --- |
| [Basics](basics/) | [Layout](basics/layout.md), [TV Layout](basics/tv.md), [Swizzle](basics/swizzle.md), [Index](basics/index_slice.md), [Composed Layout](basics/composed_layout.md) |
| [Layout Operations](operations/) | [Composition](operations/composition.md), [Complement](operations/complement.md), [left / right_inverse](operations/inverse.md), [Logical Divide](operations/logical_divide.md), [Zipped / Tiled / Flat Divide](operations/zipped_divide.md), [Local Tile](operations/local_tile.md), [Logical Product](operations/logical_product.md), [Zipped / Tiled / Flat Product](operations/zipped_product.md), [Blocked Product](operations/blocked_product.md), [Raked Product](operations/raked_product.md), [domain_offset](operations/domain_offset.md) |
| [Copy](copy/) | [make_copy_atom](copy/make_copy_atom.md), [make_tiled_copy](copy/make_tiled_copy.md), [make_tiled_copy_tv](copy/make_tiled_copy_tv.md), [make_tiled_copy_A / B / C](copy/make_tiled_copy_abc.md), [make_tmem_copy](copy/make_tmem_copy.md), [retile](copy/retile.md), [make_tiled_tma_atom](copy/make_tiled_tma_atom.md), [tma_partition](copy/tma_partition.md), [partition_S / D](copy/partition_sd.md) |
| [MMA](mma/) | [make_mma_atom](mma/make_mma_atom.md), [make_tiled_mma](mma/make_tiled_mma.md), [partition_A / B / C](mma/partition_abc.md), [partition_shape_A / B / C](mma/partition_shape_abc.md), [make_fragment_A / B / C](mma/make_fragment_abc.md), [gemm](mma/gemm.md) |
| [Utility](utility/) | [make_smem_layout_a / b / epi](utility/make_smem_layout.md) |

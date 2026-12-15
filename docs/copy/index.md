---
title: Copy
nav_order: 4
has_children: true
---

# Copy

The copy pipeline in CuTe's own layering: one instruction (`make_copy_atom`),
tiled across threads (`make_tiled_copy*`), then applied to a tensor
(`partition_S` / `partition_D`, `retile`). TMA has its own pair of tabs
because one thread issues it with a coordinate instead of an address.

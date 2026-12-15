---
title: MMA
nav_order: 5
has_children: true
---

# MMA

The matrix-multiply pipeline: one instruction (`make_mma_atom`), replicated
across warps (`make_tiled_mma`), applied to tensors (`partition_A/B/C`,
`partition_shape_A/B/C`, `make_fragment_A/B/C`), and finally `cute.gemm`.
Every MMA tab offers the same warp MMA and Hopper WGMMA atoms.

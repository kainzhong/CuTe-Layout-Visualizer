#!/usr/bin/env python3
"""Generate tests/reference.json by running tests/cases.json through CuTeDSL.

CuTeDSL is the oracle: every layout op in layout.js / cute.js and every copy
construction in tabs/*.js is a port of something in `cutlass.cute`, so the port
is correct exactly when it agrees with this.

Everything here runs at TRACE time inside a single @cute.jit function -- the
layouts are static Python objects, no GPU and no kernel launch is involved, so
this runs anywhere the `nvidia-cutlass-dsl` wheel installs.

    python3 tests/gen_reference.py            # rewrite tests/reference.json
    python3 tests/gen_reference.py --check    # regenerate and diff, exit 1 on drift

The output is committed so `npm test` works on machines without CuTeDSL. Rerun
this whenever cases.json changes or CuTeDSL is upgraded.
"""

import argparse
import json
import os
import re
import sys
import subprocess
import tempfile
from urllib.parse import parse_qs

# WGMMA and tcgen05 construction are architecture-gated. Each traces its own
# corpus (sections named with the prefix) in a fresh process targeting its
# architecture; the other sections stay on the default target.
ARCH_WORKERS = {'warpgroup_': 'sm_90a', 'tcgen05_': 'sm_100a'}
if '--worker' in sys.argv:
    os.environ['CUTE_DSL_ARCH'] = ARCH_WORKERS[sys.argv[sys.argv.index('--worker') + 1]]

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import common, cpasync, warp, warpgroup, tcgen05, OperandMajorMode

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases.json")
REFERENCE = os.path.join(HERE, "reference.json")

DTYPES = {
    "int8_t": cutlass.Int8,
    "uint8_t": cutlass.Uint8,
    "half_t": cutlass.Float16,
    "bfloat16_t": cutlass.BFloat16,
    "int16_t": cutlass.Int16,
    "uint16_t": cutlass.Uint16,
    "float": cutlass.Float32,
    "int32_t": cutlass.Int32,
    "uint32_t": cutlass.Uint32,
    "tfloat32_t": cutlass.TFloat32,
    "double": cutlass.Float64,
    "int64_t": cutlass.Int64,
    "uint64_t": cutlass.Uint64,
    "uint128_t": cutlass.Int128,
    "float_e4m3_t": cutlass.Float8E4M3FN,
    "float_e5m2_t": cutlass.Float8E5M2,
}

COPY_OPS = {
    "universal": lambda: common.CopyUniversalOp(),
    "cpasync": lambda: cpasync.CopyG2SOp(),
    # The four directional SIMT Ops. Constructed with DEFAULT memory attributes:
    # the corpus pins that they give the same Atom as CopyUniversalOp, and
    # tests/unit.js pins the separate claim that varying the attributes changes
    # nothing either (which CuTeDSL cannot be the oracle for -- there is no
    # layout difference to diff).
    "g2r": lambda: common.CopyG2ROp(),
    "r2g": lambda: common.CopyR2GOp(),
    "s2r": lambda: common.CopyS2ROp(),
    "r2s": lambda: common.CopyR2SOp(),
}

EVAL_CAP = 4096


# ── layout-string parsing ─────────────────────────────────────────────────────
# The corpus stores layouts the way a user types them into the tool. This is the
# Python twin of cute.js's parseValue/topLevelColon; keep the two in step.

def _top_level_colon(s):
    depth = 0
    for i, c in enumerate(s):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == ":" and depth == 0:
            return i
    return -1


def _parse_value(s, allow_basis=False):
    s = s.strip()
    if not s:
        raise ValueError("empty value")
    if s[0] == "(":
        depth, start, els = 0, 1, []
        for i, c in enumerate(s):
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    sub = s[start:i].strip()
                    if sub:
                        els.append(_parse_value(sub, allow_basis))
                    break
            elif c == "," and depth == 1:
                els.append(_parse_value(s[start:i], allow_basis))
                start = i + 1
        # cute.js unwraps single-element parens: (10) -> 10
        return els[0] if len(els) == 1 else tuple(els)
    if "@" in s:
        if not allow_basis:
            raise ValueError("basis stride not allowed here: %r" % s)
        k, axis = s.split("@")
        return cute.ScaledBasis(int(k), [int(axis)])
    return int(s)


def parse_layout(s, allow_basis=False):
    """A layout string -> cute.Layout, without any rank padding."""
    s = s.strip()
    ci = _top_level_colon(s)
    if ci == -1:
        return cute.make_layout(_parse_value(s))
    shape = _parse_value(s[:ci].strip())
    stride = _parse_value(s[ci + 1:].strip(), allow_basis)
    return cute.make_layout(shape, stride=stride)


def parse_tiler(spec):
    """A string is a single layout tiler; a list is a by-mode Tiler."""
    if isinstance(spec, list):
        return tuple(parse_layout(x) for x in spec)
    return parse_layout(spec)


def parse_tiler_mn(s):
    """Tiler_MN as a tuple of per-mode layouts -- the Python twin of
    `psdParseTiler` in tabs/partition_sd.js. Keep the two in step.

    Unlike `parse_tiler` above this always splits on top-level commas, so
    `(8, 16)` is two modes and `(4:1, 16:2)` -- CuTeDSL's own print form, whose
    colons are NOT top-level -- parses too."""
    t = s.strip()
    if t.startswith("("):
        depth = 0
        for i, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    if i == len(t) - 1:
                        t = t[1:-1]
                    break
    modes, depth, start = [], 0, 0
    for i, ch in enumerate(t):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            modes.append(t[start:i])
            start = i + 1
    modes.append(t[start:])
    return tuple(parse_layout(m.strip()) for m in modes if m.strip())


def parse_swizzle(spec):
    if spec in (None, "none", ""):
        return None
    b, m, s = [int(x) for x in re.split(r"[,\s]+", spec.strip()) if x != ""]
    return (b, m, s)


# ── canonical stringification ─────────────────────────────────────────────────

def canon(x):
    """Whitespace-free string, the comparison key shared with the JS side."""
    return re.sub(r"\s+", "", str(x))


def _leaves(x):
    """Flatten to a list of scalars. cute.flatten returns the scalar itself for a
    rank-1 layout, so it cannot be iterated blindly."""
    if isinstance(x, tuple):
        return [leaf for e in x for leaf in _leaves(e)]
    return [x]


def has_basis(layout):
    return any(isinstance(s, cute.ScaledBasis) for s in _leaves(cute.flatten(layout.stride)))


def eval_all(layout, cap=EVAL_CAP):
    """layout(i) for every i in the domain (capped), as strings.

    A coordinate (basis-strided) layout maps to a COORDINATE, not a 1-D offset,
    so its values are emitted as "a|b" -- axis-ordered and rank-explicit. That
    sidesteps Python's `(0,)` vs JS's `(0)` printing of a 1-tuple, which is a
    formatting difference and not something worth failing a test over."""
    n = min(cute.size(layout), cap)
    if has_basis(layout):
        return ["|".join(str(int(v)) for v in _leaves(cute.crd2idx(i, layout)))
                for i in range(n)]
    return [canon(cute.crd2idx(i, layout)) for i in range(n)]


def record(layout, cap=EVAL_CAP):
    out = {"str": canon(layout), "size": int(cute.size(layout))}
    if not has_basis(layout):
        out["cosize"] = int(cute.cosize(layout))
    out["eval"] = eval_all(layout, cap)
    return out


def dump_reference(obj, depth=0):
    """json.dumps(indent=1, sort_keys=True), except that a list of scalars
    (an eval map, a shape) stays on one line. One number per line roughly
    doubled the file size and line count for no readability gain."""
    pad, inner = " " * depth, " " * (depth + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [inner + json.dumps(k) + ": " + dump_reference(obj[k], depth + 1)
                 for k in sorted(obj)]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            return json.dumps(obj, separators=(",", ":"))
        return "[\n" + ",\n".join(inner + dump_reference(x, depth + 1) for x in obj) + "\n" + pad + "]"
    return json.dumps(obj)


# ── the op dispatch ───────────────────────────────────────────────────────────

def run_layout_op(c, allow_basis=False):
    op = c["op"]
    if op == "coalesce":
        a = parse_layout(c["a"], allow_basis)
        if "profile" in c:
            return record(cute.coalesce(a, target_profile=tuple(c["profile"])))
        return record(cute.coalesce(a))
    if op == "filter":
        # NB: cute.filter takes no target_profile, though layout.js's port does
        # (it mirrors the C++ overload). The profiled form is pinned in
        # tests/unit.js instead.
        return record(cute.filter(parse_layout(c["a"], allow_basis)))
    if op in ("right_inverse", "left_inverse"):
        if c.get("expect_error"):
            # CuTeDSL: "unable to compute the left inverse" (a sorted stride
            # that does not divide the next, or a negative stride).
            try:
                getattr(cute, op)(parse_layout(c["a"], allow_basis))
            except Exception:                               # noqa: BLE001
                return {"error": True}
            raise AssertionError("CuTeDSL unexpectedly accepted %s(%s)" % (op, c["a"]))
        return record(getattr(cute, op)(parse_layout(c["a"], allow_basis)))
    if op == "composition":
        return record(cute.composition(parse_layout(c["a"], allow_basis), parse_tiler(c["b"])))
    if op == "complement":
        return record(cute.complement(parse_layout(c["a"]), c["n"]))
    if op in ("logical_divide", "zipped_divide", "tiled_divide", "flat_divide",
              "logical_product", "zipped_product", "tiled_product", "flat_product",
              "blocked_product", "raked_product"):
        a = parse_layout(c["a"], allow_basis)
        return record(getattr(cute, op)(a, parse_tiler(c["b"])))
    if op == "size":
        return {"value": int(cute.size(parse_layout(c["a"])))}
    if op == "cosize":
        return {"value": int(cute.cosize(parse_layout(c["a"])))}
    if op == "slice_and_offset":
        layout, offset = cute.slice_and_offset(to_crd(c["crd"]), parse_layout(c["a"]))
        return {"str": canon(layout), "offset": int(offset)}
    if op == "product_each":
        return {"value": canon(cute.product_each(_parse_value(c["shape"])))}
    if op == "shape_div":
        return {"value": canon(cute.shape_div(_parse_value(c["shape"]),
                                              _parse_value(c["shape_b"])))}
    if op == "idx2crd":
        return {"value": canon(cute.idx2crd(c["idx"], _parse_value(c["shape"])))}
    if op == "crd2idx":
        return {"value": canon(cute.crd2idx(to_crd(c["crd"]), parse_layout(c["a"])))}
    raise ValueError("unknown op %r" % op)


def to_crd(x):
    """JSON coord -> CuTe coord. null is the slice marker (`None` / `_`)."""
    if isinstance(x, list):
        return tuple(to_crd(e) for e in x)
    return x


# ── local_tile ────────────────────────────────────────────────────────────────
# The tab's own input conventions, in Python. Kept next to run_local_tile rather
# than folded into parse_tiler because local_tile reads a bare `(8, 32)` as a
# SHAPE tiler -- one extent per mode of A -- where the Divide tabs read it as a
# single layout tiler. That difference ate every preset on the tab's first pass.

def parse_lt_tiler(raw):
    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    if len(lines) > 1:
        return tuple(parse_layout(l) for l in lines)
    if _top_level_colon(lines[0]) != -1:
        return parse_layout(lines[0])
    return _parse_value(lines[0])


def parse_lt_coord(raw):
    """`(1, _, 2)` -> (1, None, 2). Serves both the coord and the proj field.

    Deliberately NOT accepting CUTLASS C++'s `Step<_1, X, _1>` / `_1`: `_1` is
    Int<1>, a template parameter rather than a value, so the tab does not take it
    and neither does the corpus. Keep this in step with cute.js/ltParseProj."""
    s = raw.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    out = []
    for p in s.split(","):
        p = p.strip()
        out.append(None if p in ("", "_", "X", "x", "None", "none") else int(p))
    return tuple(out)


def run_local_tile(c):
    layout = parse_layout(c["a"], allow_basis=True)
    tiler = parse_lt_tiler(c["tiler"])
    coord = parse_lt_coord(c["coord"])
    proj = parse_lt_coord(c["proj"]) if c.get("proj") else None
    out = _local_tile_record(layout, tiler, coord, proj)
    # The same call with proj applied by hand. Recording it too lets run.js check
    # the JS port's dicing against CuTeDSL on BOTH sides rather than only on the
    # projected one.
    if "equiv" in c:
        out["equiv"] = _local_tile_record(layout, parse_lt_tiler(c["equiv"]["tiler"]),
                                          parse_lt_coord(c["equiv"]["coord"]), None)
    return out


def _local_tile_record(layout, tiler, coord, proj):
    shape = layout.shape
    rank = len(shape) if isinstance(shape, tuple) else 1
    if has_basis(layout):
        # A coordinate tensor's iterator IS a coordinate, so local_tile hands the
        # tile's origin back directly -- and statically, since nothing here is a
        # runtime value.
        t = cute.make_tensor(tuple(0 for _ in range(rank)), layout)
        g = cute.local_tile(t, tiler=tiler, coord=coord, proj=proj)
        out = record(g.layout)
        out["origin"] = [int(v) for v in g.iterator]
        return out
    # An ordinary tensor's iterator is a POINTER, whose offset is a runtime value
    # and unreadable at trace time. The identity tensor over the same shape gives
    # the same tile's origin as a coordinate instead, and CuTeDSL's own crd2idx
    # turns that into the offset the tab prints.
    t = cute.make_tensor(cute.make_ptr(cutlass.Float32, 0, cute.AddressSpace.gmem), layout)
    g = cute.local_tile(t, tiler=tiler, coord=coord, proj=proj)
    gi = cute.local_tile(cute.make_identity_tensor(shape), tiler=tiler, coord=coord, proj=proj)
    out = record(g.layout)
    out["origin"] = [int(v) for v in gi.iterator]
    out["offset"] = int(cute.crd2idx(tuple(gi.iterator), layout))
    return out


def run_make_layout_tv(c):
    thr, val = parse_layout(c["thr"]), parse_layout(c["val"])
    tiler_mn, layout_tv = cute.make_layout_tv(thr, val)
    out = {"tiler_mn": canon(tiler_mn), "layout_tv": record(layout_tv)}
    # Cross-check against the constructor the tab actually models.
    atom = cute.make_copy_atom(common.CopyUniversalOp(), DTYPES[c["dtype"]],
                               num_bits_per_copy=c["bits"])
    tc = cute.make_tiled_copy_tv(atom, thr, val)
    out["tiled_copy_layout_tv"] = canon(tc.layout_tv_tiled)
    out["tiled_copy_tiler_mn"] = canon(tc.tiler_mn)
    return out


def run_make_tiled_copy(c):
    # Optional "op" defaults to universal. It exists to pin that the tiling does
    # not depend on WHICH SIMT Op the tab picked: all six give an identical Atom,
    # so run.js checks these against the same expectations as the universal
    # cases and a divergence would surface as a failure.
    atom = cute.make_copy_atom(COPY_OPS[c.get("op", "universal")](), DTYPES[c["dtype"]],
                               num_bits_per_copy=c["bits"])
    layout_tv = parse_layout(c["tv"])
    tiler = _parse_value(c["tiler"])
    tc = cute.make_tiled_copy(atom, layout_tv, tiler)
    return {
        "layout_tv": canon(tc.layout_tv_tiled),
        "tiler_mn": canon(tc.tiler_mn),
        "atom_num_val": int(cute.size(atom.layout_src_tv, mode=[1])),
        "eval": eval_all(layout_tv),
    }


def decode_tiled_copy_url(url):
    query = url.split("?", 1)[-1].split("#", 1)[0]
    parts = parse_qs(query)["key"][0].split("-")
    feature, a = parts[0], parts[1:]
    if feature == "make_tiled_copy_ab":
        # make_tiled_copy_ab URLs append the MMA atom's Op-specific tail last.
        cfg = atom_cfg(a[1:5] + a[14:19])
        tmma = cute.make_tiled_mma(cute.make_mma_atom(make_any_mma_op(cfg)),
                                  parse_layout(a[5]), parse_tiled_mma_perm(None if a[6] == "na" else a[6]))
        dtype = DTYPES[operand_space(cfg, a[0])[1]]
        if a[7] == "s2r":
            atom = cute.make_copy_atom(common.CopyUniversalOp(), dtype, num_bits_per_copy=int(a[10]))
        else:
            key = {"ldmatrix": "ldsm8x8x16b", "ldmatrix16x8x8b": "ldsm16x8x8b", "ldmatrix16x16x8b": "ldsm16x16x8b"}[a[7]]
            atom = cute.make_copy_atom(LDSM_OPS[key](transpose=a[9] == "1", num_matrices=int(a[8])), dtype)
        return getattr(cute, "make_tiled_copy_" + a[0])(atom, tmma), dtype
    dtype = DTYPES[a[2]]
    if a[0] in WARP_COPY_OPS:
        # A warp atom's URL appends num_matrices and transpose after the layouts.
        atom = make_warp_copy_atom({"copy_op": a[0], "num_matrices": int(a[5]),
                                    "transpose": a[6] == "1"}, dtype)
    else:
        atom = cute.make_copy_atom(COPY_OPS[a[0]](), dtype, num_bits_per_copy=int(a[1]))
    if feature == "make_tiled_copy_tv":
        return cute.make_tiled_copy_tv(atom, parse_layout(a[3]), parse_layout(a[4])), dtype
    return cute.make_tiled_copy(atom, parse_layout(a[3]), parse_tiler_mn(a[4])), dtype


def run_partition_sd(c):
    """One TiledCopy, one tensor, EVERY thread.

    The tab's whole derivation is `tidfrg_S`, which CuTeDSL does not expose --
    only the per-thread slice is public. Recording every thread's base offset
    pins it anyway: tidfrg's thread mode IS that list of offsets, and its other
    two modes are the partition layout, which is the same for every thread.
    """
    if "copy_url" in c:
        tc, dtype = decode_tiled_copy_url(c["copy_url"])
        tv = tc.layout_tv_tiled
    else:
        dtype = DTYPES[c["dtype"]]
        atom = cute.make_copy_atom(COPY_OPS[c.get("op", "universal")](), dtype,
                                   num_bits_per_copy=c["bits"])
        tv = parse_layout(c["tv"])
        tc = cute.make_tiled_copy(atom, tv, parse_tiler_mn(c["tiler"]))
    tl = parse_layout(c["tensor"])
    side = c.get("side", "S")

    # The layout comes from a POINTER tensor (integer strides); the offset from
    # the identity tensor over the same shape, since an ordinary tensor's
    # iterator is a runtime pointer and unreadable at trace time.
    ptr_t = cute.make_tensor(cute.make_ptr(dtype, 0, cute.AddressSpace.gmem), tl)
    idn_t = cute.make_identity_tensor(tl.shape)

    layout, offsets = None, []
    for t in range(cute.size(tv, mode=[0])):
        thr = tc.get_slice(t)
        p = thr.partition_S(ptr_t) if side == "S" else thr.partition_D(ptr_t)
        i = thr.partition_S(idn_t) if side == "S" else thr.partition_D(idn_t)
        if layout is None:
            layout = p.layout
        offsets.append(int(cute.crd2idx(tuple(i.iterator), tl)))
    return {"tiler_mn": canon(tc.tiler_mn), "layout": record(layout), "offsets": offsets}


# Memory attributes a case may set via its optional "attrs" dict. Named here so
# a typo in cases.json is a KeyError rather than a silently ignored kwarg.
COPY_ATTRS = {
    "memory_order": lambda v: getattr(common.MemoryOrder, v),
    "memory_scope": lambda v: getattr(common.MemoryScope, v),
    "l2_prefetch_size": lambda v: getattr(common.L2PrefetchSize, v),
    "l1c_evict_priority": lambda v: getattr(common.CacheEvictionPriority, v),
    "load_cache_mode": lambda v: getattr(common.LoadCacheMode, v),
    "store_cache_mode": lambda v: getattr(common.StoreCacheMode, v),
    "shared_space": lambda v: getattr(common.SharedSpace, v),
    "invariant": bool,
}


def run_copy_atom(c):
    # `attrs` exists to pin a claim the tab makes in prose: the directional SIMT
    # Ops' memory attributes change the Atom's MLIR TYPE (and the emitted PTX)
    # but not its layouts. run.js checks every case here against the same
    # (1,N):(0,1) expectation, so an attribute that ever started mattering would
    # surface as a failure rather than as stale documentation.
    attrs = {k: COPY_ATTRS[k](v) for k, v in c.get("attrs", {}).items()}
    atom = cute.make_copy_atom(COPY_OPS[c["op"]](), DTYPES[c["dtype"]],
                               num_bits_per_copy=c["bits"], **attrs)
    return {
        "layout_src_tv": canon(atom.layout_src_tv),
        "layout_dst_tv": canon(atom.layout_dst_tv),
        "num_val": int(cute.size(atom.layout_src_tv, mode=[1])),
    }


LDSM_OPS = {
    "ldsm8x8x16b": warp.LdMatrix8x8x16bOp,
    "ldsm16x8x8b": warp.LdMatrix16x8x8bOp,
    "ldsm16x16x8b": warp.LdMatrix16x16x8bOp,
    "ldsm8x16x8b": warp.LdMatrix8x16x8bOp,
    # StMatrix shares the section: same geometry table, SRC/DST swapped.
    "stsm8x8x16b": warp.StMatrix8x8x16bOp,
    "stsm16x8x8b": warp.StMatrix16x8x8bOp,
}


# The tabs' CopyAtom Op keys (MCA_OPS) -> the LDSM_OPS entry they construct.
WARP_COPY_OPS = {"ldmatrix": "ldsm8x8x16b", "ldmatrix16x8x8b": "ldsm16x8x8b",
                 "ldmatrix16x16x8b": "ldsm16x16x8b", "ldmatrix8x16x8b": "ldsm8x16x8b",
                 "stmatrix": "stsm8x8x16b", "stmatrix16x8x8b": "stsm16x8x8b"}


def make_warp_copy_atom(c, dtype):
    op = LDSM_OPS[WARP_COPY_OPS[c["copy_op"]]](
        transpose=c["transpose"], num_matrices=c["num_matrices"])
    return cute.make_copy_atom(op, dtype)


def run_warp_tiled_copy(c):
    """make_tiled_copy / make_tiled_copy_tv over a warp-collective ldmatrix or
    stmatrix atom. layout_tv is the register (reference) side; CuTe derives the
    address side from the atom's own maps, so all three are recorded."""
    atom = make_warp_copy_atom(c, DTYPES[c["dtype"]])
    if c["ctor"] == "tv":
        tc = cute.make_tiled_copy_tv(atom, parse_layout(c["thr"]), parse_layout(c["val"]))
    else:
        tc = cute.make_tiled_copy(atom, parse_layout(c["tv"]), _parse_value(c["tiler"]))
    return {"tiler_mn": canon(tc.tiler_mn), "tv": record(tc.layout_tv_tiled),
            "src": record(tc.layout_src_tv_tiled), "dst": record(tc.layout_dst_tv_tiled)}


def run_tmem_copy(c):
    """tcgen05.make_tmem_copy(atom, tmem_tensor): the TiledCopy over a TMEM
    tensor, plus every thread's register-side partition of the identity tensor,
    i.e. which tensor coordinate each register value holds. The per-thread
    partitions share one layout and differ only in their base coordinate, so
    that layout is recorded once with a base per thread. A combination CuTe
    rejects (the atom's lanes do not exist in the tensor) records `rejected`."""
    from cutlass.cute.nvgpu import tcgen05
    store = c["op"].startswith("St")
    dtype = DTYPES[c["dtype"]]
    atom = cute.make_copy_atom(getattr(tcgen05, c["op"] + "Op")(
        getattr(tcgen05.Repetition, "x%d" % c["repeat"])), dtype)
    layout = parse_layout(c["tensor"])
    tensor = cute.make_tensor(cute.make_ptr(dtype, 0, cute.AddressSpace.tmem), layout)
    try:
        tc = tcgen05.make_tmem_copy(atom, tensor)
        tv = tc.layout_tv_tiled
    except Exception as e:                               # noqa: BLE001
        if "does not exist" in str(e) or "exists in the data layout" in str(e):
            return {"rejected": True}
        raise
    shape = tuple(int(cute.size(layout, mode=[i])) for i in range(cute.rank(layout)))
    ident = cute.make_identity_tensor(shape)
    bases, part = [], None
    for t in range(int(cute.size(tv, mode=[0]))):
        thr = tc.get_slice(t)
        p = thr.partition_S(ident) if store else thr.partition_D(ident)
        bases.append("|".join(str(int(x)) for x in p.iterator))
        if part is None:
            part = record(p.layout, int(cute.size(p.layout)))
        elif canon(p.layout) != part["str"]:
            raise AssertionError("thread %d's register partition differs from thread 0's" % t)
    # The three TiledCopy layouts are matched by exact string in run.js, so a
    # small eval sample suffices; the per-cell check is reg_partition + bases.
    sample = lambda L: record(L, 256)
    return {"tiler_mn": canon(tc.tiler_mn), "tv": sample(tv),
            "src": sample(tc.layout_src_tv_tiled), "dst": sample(tc.layout_dst_tv_tiled),
            "reg_partition": part, "reg_bases": bases}


def run_ldmatrix_atom(c):
    # No num_bits_per_copy: _make_trait never reads it for any of these Ops, the
    # instruction width being fixed by the Op. Passing one would silently do
    # nothing, which is exactly the confusion the tab's disabled field avoids.
    kwargs = {"transpose": bool(c["transpose"]),
              "num_matrices": c["num_matrices"]}
    # unpack_bits is only legal on the two 8-bit Ops; where it IS legal it
    # selects the LdsmSzPattern and changes no layout, which the JS side asserts.
    if c.get("unpack_bits"):
        kwargs["unpack_bits"] = c["unpack_bits"]
    op = LDSM_OPS[c.get("op", "ldsm8x8x16b")](**kwargs)
    atom = cute.make_copy_atom(op, DTYPES[c["dtype"]])
    return {
        "thr_id": canon(atom.thr_id),
        "src": record(atom.layout_src_tv),
        "dst": record(atom.layout_dst_tv),
    }


def run_tmem_atom(c):
    # make_copy_atom(tcgen05.<Ld|St><shape>Op(repeat), dtype). pack/unpack is
    # left at its default: it does not change ownership.
    from cutlass.cute.nvgpu import tcgen05
    op = getattr(tcgen05, ("St" if c["store"] else "Ld") + c["shape"] + "Op")(
        getattr(tcgen05.Repetition, "x%d" % c["repeat"]))
    atom = cute.make_copy_atom(op, DTYPES[c["dtype"]])
    # run.js matches these layouts by exact string, so eval is only a small
    # sanity sample of the JS evaluator. Recording full domains (up to
    # 32x16384, 370 cases) made this section ~180 MB of reference.json.
    sample = lambda L: record(L, 256)
    return {"thr_id": canon(atom.thr_id), "src": sample(atom.layout_src_tv), "dst": sample(atom.layout_dst_tv)}


MMA_OPS = {
    "f16bf16": lambda c: warp.MmaF16BF16Op(
        DTYPES[c["ab_dtype"]], DTYPES[c["acc_dtype"]], (16, 8, c["k"])),
    "tf32": lambda c: warp.MmaTF32Op((16, 8, c["k"])),
    "fp8": lambda c: warp.MmaFP8Op(
        DTYPES[c["ab_dtype"]], DTYPES[c["acc_dtype"]], (16, 8, c["k"])),
}


def run_mma_atom(c):
    # make_mma_atom takes ONLY the op -- no dtype argument, unlike
    # make_copy_atom. An MMA's input and accumulator types are part of the
    # instruction, so they live on the Op.
    atom = cute.make_mma_atom(MMA_OPS[c["op"]](c))
    return {
        "thr_id": canon(atom.thr_id),
        "shape_mnk": canon(atom.shape_mnk),
        "A": record(atom.tv_layout_A),
        "B": record(atom.tv_layout_B),
        "C": record(atom.tv_layout_C),
    }


WGMMA_LAYOUT_RECORDS = {}


def record_warpgroup_layout(layout, broadcast=False):
    """Intern identical traits across dtype/source/major-mode cases. Keep
    complete pointwise maps without repeating them hundreds of times in JSON.
    """
    key = canon(layout)
    if key not in WGMMA_LAYOUT_RECORDS:
        WGMMA_LAYOUT_RECORDS[key] = {
            'str': key, 'size': int(cute.size(layout)), 'cosize': int(cute.cosize(layout)),
            'eval': eval_all(layout, 128 if broadcast else int(cute.size(layout)))}
    return key


TCGEN05_LAYOUT_RECORDS = {}

def make_tcgen05_mma_op(c):
    """The tcgen05 dense MMA Ops the tabs offer, from a case's fields."""
    cg = tcgen05.CtaGroup.TWO if c['cta_group'] == 2 else tcgen05.CtaGroup.ONE
    src = getattr(tcgen05.OperandSource, c['a_src'])
    am, bm = (getattr(OperandMajorMode, c[key]) for key in ['a_major', 'b_major'])
    shape = (c['m'], c['n'], c['k'])
    if c['op'] == 'tc_tf32':
        return tcgen05.MmaTF32Op(shape, cg, src, am, bm)
    if c['op'] == 'tc_f16bf16':
        return tcgen05.MmaF16BF16Op(DTYPES[c['ab_dtype']], DTYPES[c['acc_dtype']], shape, cg, src, am, bm)
    if c['op'] == 'tc_i8':
        return tcgen05.MmaI8Op(DTYPES[c['ab_dtype']], shape, cg, src, am, bm)
    if c['op'] == 'tc_f8f6f4':
        return tcgen05.MmaF8F6F4Op(DTYPES[c['ab_dtype']], DTYPES[c['b_dtype']], DTYPES[c['acc_dtype']],
                                   shape, cg, src, am, bm)
    raise ValueError(c['op'])


def run_tcgen05_mma_atom(c):
    """make_mma_atom(tcgen05.Mma*Op). The thread mode is the CTA of a pair.
    Layouts are interned: they depend only on (M, N, K, cta_group). Points are
    capped at EVAL_CAP; with the CTA mode first, the cap still spans both CTAs."""
    atom = cute.make_mma_atom(make_tcgen05_mma_op(c))
    out = {'thr_id': canon(atom.thr_id), 'shape_mnk': canon(atom.shape_mnk)}
    for key in ['A', 'B', 'C']:
        layout = getattr(atom, 'tv_layout_' + key)
        name = canon(layout)
        if name not in TCGEN05_LAYOUT_RECORDS:
            TCGEN05_LAYOUT_RECORDS[name] = record(layout)
        out[key] = name
    return out


def make_warpgroup_mma_op(c):
    source = getattr(warpgroup.OperandSource, c['a_src'])
    am, bm = (getattr(OperandMajorMode, c[key]) for key in ['a_major', 'b_major'])
    shape = (64, c['n'], c['k'])
    if c['op'] == 'wg_f16bf16':
        op = warpgroup.MmaF16BF16Op(DTYPES[c['ab_dtype']], DTYPES[c['acc_dtype']], shape, source, am, bm)
    else:
        cls = warpgroup.MmaF8Op if c['op'] == 'wg_fp8' else warpgroup.MmaI8Op
        op = cls(DTYPES[c['ab_dtype']], DTYPES[c['b_dtype']], DTYPES[c['acc_dtype']], shape, source, am, bm)
    return op


def atom_cfg(inputs):
    """make_mma_atom URL fields -> an op config: [op, ab, acc, K, ...tail],
    where a WGMMA tail is N, A source, A major, B major, B dtype."""
    op, ab, acc, k = inputs[:4]
    cfg = {"op": op, "ab_dtype": "tfloat32_t" if ab == "na" else ab,
           "acc_dtype": "float" if acc == "na" else acc, "k": int(k)}
    if op.startswith("wg_"):
        n, a_src, a_major, b_major, b_dtype = inputs[4:9]
        cfg.update(n=int(n), a_src=a_src, a_major=a_major, b_major=b_major, b_dtype=b_dtype)
    return cfg


def make_any_mma_op(cfg):
    """Every MMA tab offers both families, so every MMA runner builds through this."""
    return make_warpgroup_mma_op(cfg) if cfg["op"].startswith("wg_") else MMA_OPS[cfg["op"]](cfg)


def operand_space(cfg, which):
    """(is a descriptor/SMEM operand, element dtype name) for operand A/B/C."""
    if which == "C":
        return False, cfg["acc_dtype"]
    if not cfg["op"].startswith("wg_"):
        return False, cfg["ab_dtype"]
    if which == "A":
        return cfg["a_src"] == "SMEM", cfg["ab_dtype"]
    return True, cfg["b_dtype"]


def run_warpgroup_mma_atom(c):
    atom = cute.make_mma_atom(make_warpgroup_mma_op(c))
    out = {'thr_id': canon(atom.thr_id), 'shape_mnk': canon(atom.shape_mnk)}
    for key in ['A', 'B', 'C']:
        layout = getattr(atom, 'tv_layout_' + key)
        smem = key == 'B' or (key == 'A' and c['a_src'] == 'SMEM')
        # Check every thread in the broadcast mode, then every logical value.
        # Avoid materializing 128 identical copies of a descriptor operand.
        out[key] = record_warpgroup_layout(layout, broadcast=smem)
        if smem:
            values = cute.make_layout(layout.shape[1], stride=layout.stride[1])
            out[key + '_values'] = record_warpgroup_layout(values)
    return out


def parse_tiled_mma_perm(spec):
    """permutation_mnk: None, or a 3-mode Tiler string. `_` is CuTe's no-op."""
    if spec is None:
        return None
    body = spec.strip()
    if body.startswith("(") and body.endswith(")"):
        # Strip the wrapping parens only, keeping any nested mode intact.
        depth = 0
        for i, c in enumerate(body):
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    if i == len(body) - 1:
                        body = body[1:-1]
                    break
    modes, depth, start = [], 0, 0
    for i, c in enumerate(body):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "," and depth == 0:
            modes.append(body[start:i])
            start = i + 1
    modes.append(body[start:])
    assert len(modes) == 3, "permutation_mnk must have 3 modes: %r" % spec
    return tuple(None if m.strip() in ("", "_", "x", "X", "None")
                 else parse_layout(m) for m in modes)


def _tiled_mma_frag(tmma, operand, tile, thread_step=1):
    """The (thread, value) -> tile map, read off partition_A/B/C.

    This is the oracle rather than `tv_layout_X_tiled` because it is what a
    kernel actually calls, and because the DSL's C accessor fuses the N and K
    thread modes when both exceed 1 (see the section comment in cases.json).
    One string per thread: the flat col-major offsets of its fragment, in value
    order, which is the same order the port's (FrgV, (RestX, RestY)) value mode
    enumerates."""
    ident = cute.make_identity_tensor(tile)
    rows = tile[0]
    out = []
    for thr in range(0, int(cute.size(tmma.thr_layout_vmnk)), thread_step):
        frag = getattr(tmma.get_slice(thr), "partition_" + operand)(ident)
        n = int(cute.size(frag.layout))
        out.append(",".join(str(frag[i][0] + rows * frag[i][1]) for i in range(n)))
    return ";".join(out)


def run_tiled_mma(c):
    tmma = cute.make_tiled_mma(
        cute.make_mma_atom(MMA_OPS[c["op"]](c)),
        parse_layout(c["atom_layout"]),
        parse_tiled_mma_perm(c["perm"]),
    )
    tile = [int(tmma.get_tile_size(i)) for i in range(3)]
    return {
        "thr_layout_vmnk": canon(tmma.thr_layout_vmnk),
        "tile_mnk": tile,
        "tv_A": canon(tmma.tv_layout_A_tiled),
        "tv_B": canon(tmma.tv_layout_B_tiled),
        "tv_C": canon(tmma.tv_layout_C_tiled),
        "frag_A": _tiled_mma_frag(tmma, "A", (tile[0], tile[2])),
        "frag_B": _tiled_mma_frag(tmma, "B", (tile[1], tile[2])),
        "frag_C": _tiled_mma_frag(tmma, "C", (tile[0], tile[1])),
    }


def run_warpgroup_tiled_mma(c):
    tmma = cute.make_tiled_mma(make_warpgroup_mma_op(c), parse_layout(c['atom_layout']),
                               parse_tiled_mma_perm(c['perm']))
    tile = [int(tmma.get_tile_size(i)) for i in range(3)]
    out = {'thr_layout_vmnk': canon(tmma.thr_layout_vmnk), 'tile_mnk': tile}
    for key, dims in [('A',(tile[0],tile[2])), ('B',(tile[1],tile[2])), ('C',(tile[0],tile[1]))]:
        tv = getattr(tmma, 'tv_layout_' + key + '_tiled')
        smem = key == 'B' or (key == 'A' and c['a_src'] == 'SMEM')
        out['tv_'+key] = canon(tv)
        out['frag_'+key] = _tiled_mma_frag(tmma,key,dims,128 if smem else 1)
        if smem:
            out['threads_'+key] = record(cute.make_layout(tv.shape[0],stride=tv.stride[0]))
    return out


def run_make_tiled_copy_ab(c):
    cfg = atom_cfg(c["atom"]) if "atom" in c else c
    tmma = cute.make_tiled_mma(
        cute.make_mma_atom(make_any_mma_op(cfg)),
        parse_layout(c["atom_layout"]), parse_tiled_mma_perm(c["perm"]),
    )
    smem, dtype_name = operand_space(cfg, c["operand"])
    # Operand C's CopyAtom may carry the epilogue output type instead.
    dtype = DTYPES[c.get("copy_dtype") or dtype_name]
    if c["copy_op"] in ("s2r", "r2s"):
        # The tab presents CopyUniversalOp as a load (s2r) or, for C, as the
        # epilogue store (r2s); the Atom is the same either way.
        atom = cute.make_copy_atom(common.CopyUniversalOp(), dtype,
                                   num_bits_per_copy=c["bits"])
    else:
        atom = make_warp_copy_atom(c, dtype)
    tc = getattr(cute, "make_tiled_copy_" + c["operand"])(atom, tmma)
    tile = [int(tmma.get_tile_size(i)) for i in {"A": [0, 2], "B": [1, 2], "C": [0, 1]}[c["operand"]]]
    if smem:
        # A WGMMA descriptor operand: CuTeDSL builds a TiledCopy whose thread
        # mode broadcasts, so every thread of a warpgroup receives the whole
        # tile. The tab rejects it; pin that broadcast as the reason.
        tv = tc.layout_tv_tiled
        thr = cute.make_layout(tv.shape[0], stride=tv.stride[0])
        return {"descriptor": True, "tv": canon(tv),
                "warpgroup_broadcast": all(int(thr(t)) == int(thr(0)) for t in range(128))}
    # run.js checks every grid entry against these maps, so record them over
    # their full domain: a WGMMA TiledCopy, or an 8-bit .x1 one (128 threads x
    # 64 values), exceeds EVAL_CAP.
    full = lambda L: record(L, int(cute.size(L)))
    return {"tv": full(tc.layout_tv_tiled), "src": full(tc.layout_src_tv_tiled),
            "dst": full(tc.layout_dst_tv_tiled), "tiler_mn": canon(tc.tiler_mn),
            "tile": tile, "atom_src": record(atom.layout_src_tv),
            "atom_dst": record(atom.layout_dst_tv),
            "mma_tv": record(getattr(tmma, "tv_layout_" + c["operand"] + "_tiled"))}


def run_partition_abc(c):
    """One TiledMMA, one operand, one tensor, EVERY thread.

    `thrfrg_A/B/C` is not public either, so this is pinned the same way
    `partition_sd` is: the returned layout (identical for every thread) plus the
    base offset of each one, which together are the whole of it.

    The permutation cases are the reason the section exists. `permutation_mnk`
    folds into the returned Rest modes -- flat when it is a plain multiple, a
    NESTED tuple when it is a layout -- which is the one structural way
    partition_A differs from partition_S. Diffing the printed layout catches
    either drifting.
    """
    if "atom" in c:
        op_cfg = atom_cfg(c["atom"])
    else:
        op_cfg = {"op": c["op"], "ab_dtype": c.get("ab") or "half_t",
                  "acc_dtype": c.get("acc") or "float", "k": c["k"]}
    tmma = cute.make_tiled_mma(
        cute.make_mma_atom(make_any_mma_op(op_cfg)),
        parse_layout(c["atom_layout"]),
        parse_tiled_mma_perm(c["perm"]),
    )
    tl = parse_layout(c["tensor"])
    which = c["which"]
    # A WGMMA descriptor operand's make_fragment needs an SMEM tensor of the
    # operand's real element type (the descriptor recast depends on its width).
    smem, dtype_name = operand_space(op_cfg, which)
    if "atom" in c:
        space = cute.AddressSpace.smem if smem else cute.AddressSpace.gmem
        ptr_t = cute.make_tensor(cute.make_ptr(DTYPES[dtype_name], 0, space, assumed_align=16), tl)
    else:
        ptr_t = cute.make_tensor(cute.make_ptr(cutlass.Float16, 0, cute.AddressSpace.gmem), tl)
    idn_t = cute.make_identity_tensor(tl.shape)

    layout, fragment, offsets = None, None, []
    for t in range(int(cute.size(tmma.thr_layout_vmnk))):
        thr = tmma.get_slice(t)
        p = getattr(thr, "partition_" + which)(ptr_t)
        i = getattr(thr, "partition_" + which)(idn_t)
        if layout is None:
            layout = p.layout
            # make_fragment_X takes the ALREADY-PARTITIONED tensor -- that is
            # what lets it copy the partition's mode order so the load into
            # registers vectorizes (mma_atom.hpp:121-127).
            fragment = getattr(thr, "make_fragment_" + which)(p).layout
        offsets.append(int(cute.crd2idx(tuple(i.iterator), tl)))
    return {
        "tile_mnk": [int(tmma.get_tile_size(i)) for i in range(3)],
        "thr_layout_vmnk": canon(tmma.thr_layout_vmnk),
        "layout": record(layout),
        "fragment": record(fragment),
        "offsets": offsets,
    }


def run_partition_shape_abc(c):
    """TiledMMA.partition_shape_X(shape): a SHAPE, with no thread and no strides.

    C++ CuTe builds it as the shape of partition_X over a dummy compact layout
    (mma_atom.hpp:563-610), but CuTeDSL's op differs where it matters: Rest
    modes come back flat even when a permuting layout makes partition_X's Rest
    nested, and a mode SMALLER than one warp tile rounds up to 1. Both are
    pinned here. `fragment` is make_fragment_X on that shape -- where the
    strides a shape lacks actually come from.
    """
    if "atom" in c:
        op_cfg = atom_cfg(c["atom"])
    else:
        op_cfg = {"op": c["op"], "ab_dtype": c.get("ab") or "half_t",
                  "acc_dtype": c.get("acc") or "float", "k": c["k"]}
    tmma = cute.make_tiled_mma(
        cute.make_mma_atom(make_any_mma_op(op_cfg)),
        parse_layout(c["atom_layout"]),
        parse_tiled_mma_perm(c["perm"]),
    )
    shape = _parse_value(c["shape"])
    fn = getattr(tmma, "partition_shape_" + c["which"])
    if c.get("expect_error"):
        try:
            fn(shape)
        except Exception:                                   # noqa: BLE001
            return {"error": True}
        raise AssertionError("CuTeDSL unexpectedly accepted partition_shape_%s%s"
                             % (c["which"], c["shape"]))
    result = fn(shape)
    out = {"input": record(cute.make_layout(shape)), "shape": canon(result)}
    if operand_space(op_cfg, c["which"])[0]:
        # A WGMMA descriptor operand has no fragment of a bare shape.
        try:
            getattr(tmma, "make_fragment_" + c["which"])(result)
        except Exception:                                   # noqa: BLE001
            out["fragment_error"] = True
            return out
        raise AssertionError("CuTeDSL unexpectedly built a descriptor fragment from a shape")
    fragment = getattr(tmma, "make_fragment_" + c["which"])(result)
    # The input as CuTe reads a bare shape: make_layout(shape), column-major.
    # The tab draws it; C++'s partition_shape partitions exactly this layout.
    out["fragment"] = record(fragment.layout)
    return out


def run_retile(c):
    dtype = DTYPES[c["dtype"]]
    if c["op"] == "universal":
        atom = cute.make_copy_atom(common.CopyUniversalOp(), dtype, num_bits_per_copy=c["bits"])
    else:
        key = {"ldmatrix": "ldsm8x8x16b", "ldmatrix16x8x8b": "ldsm16x8x8b", "ldmatrix16x16x8b": "ldsm16x16x8b"}[c["op"]]
        atom = cute.make_copy_atom(LDSM_OPS[key](transpose=c["transpose"], num_matrices=c["nm"]), dtype)
    tc = cute.make_tiled_copy(atom, parse_layout(c["tv"]), tuple(c["tile"]))
    tensor = cute.make_tensor(cute.make_ptr(dtype, 0, cute.AddressSpace.rmem), parse_layout(c["input"]))
    result = tc.get_slice(0).retile(tensor)
    out = record(result.layout)
    out["atom_values"] = int(cute.size(atom.layout_dst_tv, mode=[1]))
    return out


def run_make_fragment_abc(c):
    """The tab's direct input: a layout that has already been partitioned."""
    if "atom" in c:
        op_cfg = atom_cfg(c["atom"])
    else:
        op_cfg = {"op": c["op"], "ab_dtype": c.get("ab") or "half_t",
                  "acc_dtype": c.get("acc") or "float", "k": c["k"]}
    atom = cute.make_mma_atom(make_any_mma_op(op_cfg))
    part = parse_layout(c["partition"])
    smem, dtype = operand_space(op_cfg, c["which"])
    if "atom" not in c:
        dtype = c["acc"] if c["which"] == "C" else c["ab"]
    space = cute.AddressSpace.smem if smem else cute.AddressSpace.gmem
    tensor = cute.make_tensor(cute.make_ptr(DTYPES[dtype], 0, space, assumed_align=16), part)
    selected = None
    if "slice" in c:
        layout, offset = cute.slice_and_offset(to_crd(c["slice"]), part)
        tensor = tensor[to_crd(c["slice"])]
        selected = {"partition": record(layout), "source_offset": int(offset)}
    frag = getattr(atom, "make_fragment_" + c["which"])(tensor).layout
    result = record(frag)
    if selected is not None:
        result.update(selected)
    return result


def _smem_layout(spec, sw):
    base = parse_layout(spec)
    if sw is None:
        return base
    return cute.make_composed_layout(cute.make_swizzle(*sw), 0, base)


def _tma_inputs(c):
    dtype = DTYPES[c["dtype"]]
    g = cute.make_tensor(
        cute.make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=16),
        parse_layout(c["gmem"]))
    sw = parse_swizzle(c["swizzle"])
    return dtype, g, _smem_layout(c["smem"], sw), _parse_value(c["tiler"]), sw


# The tab's Op picker keys. The plain store builds the same atom and
# coordinate tensor as the load; the s2g cases pin that.
TMA_OPS = {
    "tma_g2s": lambda: cpasync.CopyBulkTensorTileG2SOp(),
    "tma_s2g": lambda: cpasync.CopyBulkTensorTileS2GOp(),
}


def _tma_op(c):
    return TMA_OPS[c.get("op", "tma_g2s")]()


def run_tma_atom(c):
    dtype, g, slay, tiler, _sw = _tma_inputs(c)
    atom, tma_tensor = cpasync.make_tiled_tma_atom(_tma_op(c), g, slay, tiler)
    num_val = int(cute.size(atom.layout_src_tv, mode=[1]))
    return {
        "num_val": num_val,
        "num_bits": num_val * dtype.width,
        "layout_src_tv": canon(atom.layout_src_tv),
        "tma_tensor": canon(tma_tensor.layout),
    }


def run_tma_partition(c):
    dtype, g, slay, tiler, sw = _tma_inputs(c)
    # atom_tiler builds the atom over a SMALLER box than the tile being
    # partitioned, which is what makes TMA_Iter > 1. Without it the atom covers
    # the whole tile and TMA_Iter is degenerate.
    if "atom_tiler" in c:
        atom, gA = cpasync.make_tiled_tma_atom(
            _tma_op(c), g,
            _smem_layout(c["atom_smem"], sw), _parse_value(c["atom_tiler"]))
    else:
        atom, gA = cpasync.make_tiled_tma_atom(_tma_op(c), g, slay, tiler)
    sA = cute.make_tensor(
        cute.make_ptr(dtype, 0, cute.AddressSpace.smem, assumed_align=16), slay)
    sT = cute.group_modes(sA, 0, 2)          # ((tile)) -- no Rest on the smem side
    gT = cute.zipped_divide(gA, tiler)       # ((tile), (rest...)) -- mode 0 IS the tile
    tAsA, tAgA = cpasync.tma_partition(atom, 0, cute.make_layout(1), sT, gT)
    return {
        "num_val": int(cute.size(atom.layout_src_tv, mode=[1])),
        # The pre-grouped tensors, exactly as tma_partition received them. The JS
        # side is fed these strings, so it is tested on CuTe's own output.
        "smem_grouped": canon(sT.layout),
        "gmem_grouped": canon(gT.layout),
        "tAsA": canon(tAsA.layout),
        "tAgA": canon(tAgA.layout),
    }


def run_composed_layout(c):
    base = parse_layout(c['base'], allow_basis=True)
    offset = _parse_value(c['offset'])
    inner = (cute.make_swizzle(*parse_swizzle(c['inner'])) if c['kind'] == 'swizzle'
             else parse_layout(c['inner']))
    result = cute.make_composed_layout(inner, offset, base)
    n = int(cute.size(base))
    def plain_value(i):
        x = cute.crd2idx(i, base)
        return list(map(int, x)) if isinstance(x, tuple) else int(x)
    # CuTeDSL 4.8 constructs a tuple-offset ComposedLayout but its MLIR
    # crd2idx cannot evaluate it. Evaluate its actual CuTe components instead.
    def evaluate(i):
        coord = cute.idx2crd(i, base.shape)
        if has_basis(base):
            intermediate = cute.crd2idx(coord, result.outer)
            shifted = tuple(int(x) + int(y) for x, y in zip(intermediate, result.offset))
            return int(cute.crd2idx(shifted, result.inner))
        return int(cute.crd2idx(coord, result))
    return {'size': int(cute.size(result)),
            'plain': [plain_value(i) for i in range(n)],
            'values': [evaluate(i) for i in range(n)]}


def run_swizzle(c):
    b, m, s = parse_swizzle(c["bms"])
    base = parse_layout(c["layout"])
    composed = cute.make_composed_layout(cute.make_swizzle(b, m, s), 0, base)
    n = min(cute.size(base), EVAL_CAP)
    return {
        "plain": [int(cute.crd2idx(i, base)) for i in range(n)],
        "swizzled": [int(cute.crd2idx(i, composed)) for i in range(n)],
    }


def run_domain_offset(c):
    parts = c['tensor'].split(' o ', 1)
    layout = parse_layout(parts[-1], allow_basis=True)
    basis = has_basis(layout)
    if len(parts) == 2:
        origin = _parse_value(parts[0])
    elif basis:
        ndim = max(int(x) for x in re.findall(r'@(\d+)', parts[-1])) + 1
        origin = tuple(0 for _ in range(ndim))
    else:
        origin = 0
    coord = _parse_value(c['coord'])
    if not isinstance(layout.shape, tuple) and isinstance(coord, tuple) and len(coord) == 1:
        coord = coord[0]
    tensor = cute.make_tensor(origin, layout)
    result = cute.domain_offset(coord, tensor)
    def iterator_value(x):
        return [int(v) for v in x] if isinstance(x, tuple) else int(x)
    def values(t):
        return ['|'.join(str(int(v)) for v in _leaves(t[i])) if basis else str(int(t[i]))
                for i in range(int(cute.size(t.layout)))]
    identity = cute.make_identity_tensor(layout.shape)
    normalized = cute.domain_offset(coord, identity).iterator
    def in_domain(crd, shape):
        if isinstance(shape, tuple):
            return all(in_domain(c, s) for c, s in zip(crd, shape))
        return 0 <= int(crd) < int(shape)
    if isinstance(layout.shape, tuple) and len(layout.shape) > 1:
        row_crd, row_shape = normalized[0], layout.shape[0]
        col_crd, col_shape = normalized[1:], layout.shape[1:]
    else:
        row_crd, row_shape = normalized, layout.shape
        col_crd, col_shape = 0, 1
    selected_grid = [int(cute.crd2idx(c, cute.make_layout(s))) if in_domain(c, s) else None
                     for c, s in [(row_crd, row_shape), (col_crd, col_shape)]]
    return {'layout': record(result.layout), 'delta': iterator_value(cute.crd2idx(coord,layout)),
            'initial': iterator_value(tensor.iterator), 'shifted': iterator_value(result.iterator),
            'before': values(tensor), 'after': values(result), 'selected_grid': selected_grid}


def run_index(c):
    crd = to_crd(c["crd"])
    # Rank-one tuple coordinates are accepted by the UI for scalar-shaped layouts.
    layout = parse_layout(c["a"])
    if not isinstance(layout.shape, tuple) and isinstance(crd, tuple) and len(crd) == 1:
        crd = crd[0]
    result, offset = cute.slice_and_offset(crd, layout)
    return {"layout": record(result), "offset": int(offset)}


def run_gemm(c):
    mma = c["mma"]
    atom_layout, perm = mma[4], mma[5]
    cfg = atom_cfg(mma[:4] + mma[6:])
    atom = cute.make_mma_atom(make_any_mma_op(cfg))
    tmma = cute.make_tiled_mma(atom, parse_layout(atom_layout),
                              parse_tiled_mma_perm(None if perm == "na" else perm))
    layouts = {x: parse_layout(c[x] or c["c"]) for x in ("a", "b", "c", "d")}

    def operand_tensor(x, layout):
        smem, dtype = operand_space(cfg, "C" if x in ("c", "d") else x.upper())
        if not smem:
            return cute.make_rmem_tensor(layout, DTYPES[dtype])
        # A WGMMA SMEM operand is a descriptor tensor. Build one descriptor
        # iterator from an SMEM atom block, then view it with the case layout.
        shape = int(atom.shape_mnk[0 if x == "a" else 1]), int(atom.shape_mnk[2])
        block = cute.make_tensor(cute.make_ptr(DTYPES[dtype], 0, cute.AddressSpace.smem, assumed_align=128),
                                 cute.make_layout((shape, 1, 1)))
        frag = getattr(atom, "make_fragment_" + x.upper())(block)
        return cute.make_tensor(frag.iterator, layout)

    tensors = {x: operand_tensor(x, l) for x, l in layouts.items()}
    # Exercise the real API as well as the operand views below. The combined
    # generator traces IR; it does not execute arithmetic or assert issue order.
    if c.get("expect_error"):
        try:
            cute.gemm(tmma, tensors["d"], tensors["a"], tensors["b"], tensors["c"])
        except Exception:
            return {"error": True}
        raise AssertionError("CuTeDSL unexpectedly accepted an invalid GEMM")
    cute.gemm(tmma, tensors["d"], tensors["a"], tensors["b"], tensors["c"])
    ar, cr = cute.rank(layouts["a"]), cute.rank(layouts["c"])
    dispatch = {(1,1):1, (1,2):2, (2,2):3, (2,3):4, (3,3):5}[(ar,cr)]
    m = 1 if dispatch == 1 else int(cute.size(layouts["a"], mode=[1]))
    n = 1 if dispatch == 1 else int(cute.size(layouts["b"], mode=[1]))
    ks = int(cute.size(layouts["a"], mode=[2])) if dispatch == 5 else 1
    calls = []
    for ki in range(ks):
        for ni in range(n):
            for mi in range(m):
                call = {"m": mi, "n": ni, "k": ki}
                for x, tensor in tensors.items():
                    if dispatch == 1:
                        sliced, offset = layouts[x], 0
                    else:
                        coord = (None, mi) if x == "a" else (None, ni) if x == "b" else (None, mi, ni)
                        if dispatch == 5 and x in ("a", "b"):
                            coord += (ki,)
                        sliced, offset = cute.slice_and_offset(coord, layouts[x])
                        # Tensor indexing must return that same relative layout.
                        if canon(tensor[coord].layout) != canon(sliced):
                            raise AssertionError("tensor indexing disagrees with slice_and_offset")
                    call[x] = [int(cute.crd2idx(i, sliced)) + int(offset)
                               for i in range(int(cute.size(sliced)))]
                calls.append(call)
    base_mnk = [int(atom.shape_mnk[i]) * int(cute.size(tmma.thr_layout_vmnk, mode=[i+1]))
                for i in range(3)]
    final_mnk = [extent * repeats for extent,repeats in zip(base_mnk, [m,n,ks])]
    return {"base_mnk": base_mnk, "final_mnk": final_mnk,
            "dispatch": dispatch, "mnk": [m,n,ks], "calls": calls,
            "warps": int(cute.size(tmma.thr_layout_vmnk)) // 32,
            "tile_mnk": [int(tmma.get_tile_size(i)) for i in range(3)],
            "layouts": {x: record(l) for x,l in layouts.items()}}


def run_smem_layout(c):
    from cutlass.utils import hopper_helpers
    from cutlass.tensor_utils import LayoutEnum
    kind = c['kind']
    enum = getattr(LayoutEnum, c['layout_enum'])
    tile = _parse_value(c['tiler'])
    dtype = DTYPES[c['dtype']]
    if kind == 'epi':
        layout = hopper_helpers.make_smem_layout_epi(
            dtype, enum, tile, c['stages'],
            _parse_value(c['target']) if c.get('target') else None,
            _parse_value(c['order']) if c.get('order') else None)
    else:
        layout = getattr(hopper_helpers, 'make_smem_layout_' + kind)(enum, tile, dtype, c['stages'])
    base = layout.outer
    sw = canon(layout.inner)
    return {'layout': record(base), 'swizzle': sw,
            'eval': [canon(cute.crd2idx(i,layout)) for i in range(int(cute.size(base)))]}


SECTIONS = [
    ("composed_layout", run_composed_layout),
    ("domain_offset", run_domain_offset),
    ("smem_layout", run_smem_layout),
    ("gemm", run_gemm),
    ("index", run_index),
    ("layout_ops", lambda c: run_layout_op(c, allow_basis=False)),
    ("basis_ops", lambda c: run_layout_op(c, allow_basis=True)),
    ("make_layout_tv", run_make_layout_tv),
    ("make_tiled_copy", run_make_tiled_copy),
    ("warp_tiled_copy", run_warp_tiled_copy),
    ("copy_atom", run_copy_atom),
    ("ldmatrix_atom", run_ldmatrix_atom),
    ("tmem_atom", run_tmem_atom),
    ("tmem_copy", run_tmem_copy),
    ("mma_atom", run_mma_atom),
    ("warpgroup_mma_atom", run_warpgroup_mma_atom),
    ("warpgroup_tiled_mma", run_warpgroup_tiled_mma),
    # The same consumer runners, traced in the SM90a worker for WGMMA cases.
    ("warpgroup_partition_abc", run_partition_abc),
    ("warpgroup_partition_shape_abc", run_partition_shape_abc),
    ("warpgroup_make_fragment_abc", run_make_fragment_abc),
    ("warpgroup_gemm", run_gemm),
    ("warpgroup_make_tiled_copy_ab", run_make_tiled_copy_ab),
    ("warpgroup_partition_sd", run_partition_sd),
    ("tcgen05_mma_atom", run_tcgen05_mma_atom),
    ("tiled_mma", run_tiled_mma),
    ("make_tiled_copy_ab", run_make_tiled_copy_ab),
    ("tma_atom", run_tma_atom),
    ("tma_partition", run_tma_partition),
    ("partition_sd", run_partition_sd),
    ("partition_abc", run_partition_abc),
    ("partition_shape_abc", run_partition_shape_abc),
    ("make_fragment_abc", run_make_fragment_abc),
    ("retile", run_retile),
    ("local_tile", run_local_tile),
    ("swizzle", run_swizzle),
]


def build(cases, out, failures):
    for name, fn in SECTIONS:
        section = out.setdefault(name, {})
        for c in cases.get(name, []):
            try:
                section[c["id"]] = fn(c)
            except Exception as e:                       # noqa: BLE001
                failures.append("%s/%s: %s: %s" % (name, c["id"], type(e).__name__, e))


def missing_cases(cases, out, failures):
    """Case ids the trace never produced -- i.e. ones that died mid-trace.
    A case that raised is recorded in `failures` and reported separately."""
    failed = {f.split(":", 1)[0] for f in failures}
    gone = []
    for name, _ in SECTIONS:
        have = out.get(name, {})
        for c in cases.get(name, []):
            key = "%s/%s" % (name, c["id"])
            if c["id"] not in have and key not in failed:
                gone.append(key)
    return gone


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--section", action="append", choices=[name for name, _ in SECTIONS],
                    help="regenerate only selected sections, preserving the other oracle sections")
    ap.add_argument("--check", action="store_true",
                    help="regenerate and fail if it differs from the committed file")
    ap.add_argument('--worker', choices=sorted(ARCH_WORKERS), help=argparse.SUPPRESS)
    ap.add_argument('--output', default=REFERENCE, help=argparse.SUPPRESS)
    args = ap.parse_args()

    with open(CASES) as f:
        cases = json.load(f)
    if args.section:
        cases = {name: rows for name, rows in cases.items() if name in args.section}
    def worker_of(name):
        return next((prefix for prefix in ARCH_WORKERS if name.startswith(prefix)), None)
    cases = {name: rows for name, rows in cases.items() if worker_of(name) == args.worker}

    data, failures = {}, []

    @cute.jit
    def trace():
        # Every layout here is static, so the whole body runs at TRACE time and
        # `data` is fully populated before any MLIR is emitted.
        build(cases, data, failures)

    try:
        trace()
    except Exception as e:                               # noqa: BLE001
        # We only ever wanted the trace-time Python values. Some CuTeDSL entry
        # points (make_tiled_tma_atom in particular) also emit IR, and compiling
        # a few dozen unrelated TMA descriptors in one function can fail to
        # legalize even though every individual trace succeeded. That is a
        # property of this harness, not of the cases -- so it is only an error
        # if a case is actually missing from `data`.
        gone = missing_cases(cases, data, failures)
        if gone:
            print("Trace aborted at %s: %s" % (type(e).__name__, e), file=sys.stderr)
            print("Cases never reached:", file=sys.stderr)
            for g in gone:
                print("  " + g, file=sys.stderr)
            return 1
        print("note: MLIR compilation of the trace failed (%s), but every case was "
              "evaluated at trace time -- results are complete." % type(e).__name__,
              file=sys.stderr)

    if failures:
        print("Cases CuTeDSL could not evaluate:", file=sys.stderr)
        for f in failures:
            print("  " + f, file=sys.stderr)
        return 1

    if not args.worker:
        for prefix in ARCH_WORKERS:
            if args.section and not any(name.startswith(prefix) for name in args.section):
                continue
            with tempfile.TemporaryDirectory() as directory:
                target = os.path.join(directory, prefix + 'worker.json')
                subprocess.run([sys.executable, __file__, '--worker', prefix, '--output', target], check=True)
                with open(target) as f:
                    worker = json.load(f)
                    for name in worker:
                        if name.startswith(prefix):
                            data[name] = worker[name]
    elif args.worker == 'warpgroup_':
        data['warpgroup_mma_atom']['_layouts'] = WGMMA_LAYOUT_RECORDS
    elif args.worker == 'tcgen05_':
        data['tcgen05_mma_atom']['_layouts'] = TCGEN05_LAYOUT_RECORDS

    if args.section and not args.worker:
        with open(args.output) as f:
            existing = json.load(f)
        data = {**{k:v for k,v in existing.items() if not k.startswith('_')},
                **{k:v for k,v in data.items() if k in args.section}}

    text = dump_reference(
        {"_generated_by": "tests/gen_reference.py (CuTeDSL oracle) -- do not edit by hand",
         "_cutlass_version": getattr(cutlass, "__version__", "unknown"),
         **data}) + "\n"

    if args.check:
        if not os.path.exists(REFERENCE):
            print("reference.json is missing; run without --check", file=sys.stderr)
            return 1
        with open(REFERENCE) as f:
            old = f.read()
        if old != text:
            print("reference.json is out of date -- rerun tests/gen_reference.py",
                  file=sys.stderr)
            return 1
        print("reference.json is up to date")
        return 0

    with open(args.output, "w") as f:
        f.write(text)
    total = sum(len(v) for v in data.values())
    print("wrote %s (%d cases across %d sections)" % (args.output, total, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

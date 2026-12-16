#!/usr/bin/env node
// ═══════════════════════════════════════════════════════
//  Differential tests: the JS port vs CuTeDSL
//
//  Every layout op in layout.js / cute.js and every copy construction in
//  tabs/*.js is a port of something in `cutlass.cute`. This runs the shared
//  corpus (tests/cases.json) through the JS port and diffs the result against
//  tests/reference.json, which tests/gen_reference.py produced by running the
//  SAME corpus through CuTeDSL.
//
//      node tests/run.js                # run everything
//      node tests/run.js layout_ops     # run only sections matching a filter
//      node tests/run.js --verbose      # print every passing case too
//
//  Regenerating the reference needs CuTeDSL installed; running these tests does
//  not, which is why reference.json is committed.
// ═══════════════════════════════════════════════════════

'use strict';

const fs = require('fs');
const path = require('path');
const { performance } = require('perf_hooks');
const { loadVisualizer, parseExact, parseTiler, fmt, evalAll } = require('./harness');
const { runUnitTests } = require('./unit');
const { runDomSmoke } = require('./dom_smoke');

(async () => {
const runStarted = performance.now();
const V = loadVisualizer();
const CASES = JSON.parse(fs.readFileSync(path.join(__dirname, 'cases.json'), 'utf8'));
const REF = JSON.parse(fs.readFileSync(path.join(__dirname, 'reference.json'), 'utf8'));

const argv = process.argv.slice(2);
const VERBOSE = argv.includes('--verbose') || argv.includes('-v');
const TIMINGS = argv.includes('--timings');
const FILTERS = argv.filter(a => !a.startsWith('-'));

// ═══════════════════════════════════════════════════════
//  Tiny test framework
// ═══════════════════════════════════════════════════════

const C = process.stdout.isTTY
  ? { red: '\x1b[31m', green: '\x1b[32m', dim: '\x1b[2m', bold: '\x1b[1m', off: '\x1b[0m' }
  : { red: '', green: '', dim: '', bold: '', off: '' };

const results = { pass: 0, fail: 0, skip: 0, failures: [] };
let currentSection = '';
let timedSection = null;

function finishSectionTiming() {
  if (TIMINGS && timedSection) {
    console.log(`  time ${timedSection.name}: ${((performance.now() - timedSection.started) / 1000).toFixed(3)}s`);
    timedSection = null;
  }
}

function section(name) {
  finishSectionTiming();
  currentSection = name;
  if (!FILTERS.length || FILTERS.some(f => name.includes(f))) {
    if (TIMINGS) timedSection = {name, started: performance.now()};
    process.stdout.write(`\n${C.bold}${name}${C.off}\n`);
    return true;
  }
  return false;
}

/** One assertion. `what` names the quantity so a failure says which field drifted. */
function check(id, what, actual, expected) {
  const a = String(actual), e = String(expected);
  if (a === e) {
    results.pass++;
    if (VERBOSE) console.log(`  ${C.green}ok${C.off} ${id} ${C.dim}${what} = ${a}${C.off}`);
    return true;
  }
  results.fail++;
  const msg = `${currentSection}/${id}: ${what}\n      js  = ${a}\n      cute= ${e}`;
  results.failures.push(msg);
  console.log(`  ${C.red}FAIL${C.off} ${id} ${C.dim}${what}${C.off}\n      js  = ${a}\n      cute= ${e}`);
  return false;
}

/** Run `fn`, reporting a throw as a failure rather than aborting the suite. */
function guard(id, fn) {
  try {
    fn();
  } catch (e) {
    results.fail++;
    const msg = `${currentSection}/${id}: threw ${e.message}`;
    results.failures.push(msg);
    console.log(`  ${C.red}THREW${C.off} ${id}: ${e.message}`);
  }
}

/** Warp cases name `op`/`k`; WGMMA cases carry the make_mma_atom URL fields
 *  as `atom`. Every MMA consumer section runs both through the same checks. */
function mmaAtomOf(c) {
  return c.atom ? V.mmaDecodeAtomInputs(c.atom).atom : V.mmaWarpAtom(c.op, c.k);
}

function refFor(sectionName, id) {
  const r = (REF[sectionName] || {})[id];
  if (!r) {
    results.skip++;
    console.log(`  ${C.dim}skip${C.off} ${id} (no reference — rerun tests/gen_reference.py)`);
  }
  return r;
}

// ═══════════════════════════════════════════════════════
//  Shared comparison for a layout-valued result
// ═══════════════════════════════════════════════════════

/** Compare a produced Layout against the reference record: the printed layout,
 *  its size/cosize, and its value at every point of the domain. The pointwise
 *  check is the one that matters — two different strings can describe the same
 *  map, but a divergent value is always a real bug. */
function checkLayout(id, L, ref, { points = true } = {}) {
  check(id, 'layout', fmt(V, L), ref.str);
  if (ref.size !== undefined) check(id, 'size', L.size(), ref.size);
  if (ref.cosize !== undefined) check(id, 'cosize', L.cosize(), ref.cosize);
  if (points && ref.eval) {
    const got = evalAll(V, L, ref.eval.length);
    const bad = got.findIndex((x, i) => x !== ref.eval[i]);
    if (bad === -1 && got.length === ref.eval.length) {
      results.pass++;
      if (VERBOSE) console.log(`  ${C.green}ok${C.off} ${id} ${C.dim}eval[${got.length}]${C.off}`);
    } else if (got.length !== ref.eval.length) {
      check(id, 'eval length', got.length, ref.eval.length);
    } else {
      check(id, `eval[${bad}]`, got[bad], ref.eval[bad]);
    }
  }
}

// ═══════════════════════════════════════════════════════
//  1. Layout algebra  (layout.js, the pycute port)
// ═══════════════════════════════════════════════════════

const UNARY = ['coalesce', 'filter', 'right_inverse', 'left_inverse'];
const BINARY = ['composition', 'logical_divide', 'zipped_divide', 'tiled_divide',
                'flat_divide', 'logical_product', 'zipped_product', 'tiled_product',
                'flat_product', 'blocked_product', 'raked_product'];

/** JSON coord -> JS coord. null is the slice marker, matching layout.js's `slice_`. */
function toCrd(x) { return Array.isArray(x) ? x.map(toCrd) : x; }

function runLayoutOps(sectionName, basis) {
  if (!section(sectionName)) return;
  for (const c of CASES[sectionName]) {
    const ref = refFor(sectionName, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const opts = { basis };
      if (ref.error) {
        let rejected = false;
        try { V[c.op](parseExact(V, c.a, opts)); } catch (_) { rejected = true; }
        check(c.id, 'rejected by CuTeDSL and JS', rejected, true);
        return;
      }
      if (UNARY.includes(c.op)) {
        // coalesce / filter take an optional target profile, which decides how
        // deep the merge goes (`[1,1]` == CuTe's Shape<Shape<_1,_1>>).
        checkLayout(c.id, V[c.op](parseExact(V, c.a, opts), c.profile), ref);
      } else if (BINARY.includes(c.op)) {
        checkLayout(c.id, V[c.op](parseExact(V, c.a, opts), parseTiler(V, c.b)), ref);
      } else if (c.op === 'complement') {
        checkLayout(c.id, V.complement(parseExact(V, c.a), c.n), ref);
      } else if (c.op === 'size') {
        check(c.id, 'size', V.size(parseExact(V, c.a)), ref.value);
      } else if (c.op === 'cosize') {
        check(c.id, 'cosize', V.cosize(parseExact(V, c.a)), ref.value);
      } else if (c.op === 'slice_and_offset') {
        const [L, off] = V.slice_and_offset(toCrd(c.crd), parseExact(V, c.a));
        check(c.id, 'sliced layout', fmt(V, L), ref.str);
        check(c.id, 'offset', off, ref.offset);
      } else if (c.op === 'product_each') {
        check(c.id, 'product_each', fmt(V, V.product_each(V.parseValue(c.shape))), ref.value);
      } else if (c.op === 'shape_div') {
        check(c.id, 'shape_div',
              fmt(V, V.shape_div(V.parseValue(c.shape), V.parseValue(c.shape_b))), ref.value);
      } else if (c.op === 'idx2crd') {
        check(c.id, 'idx2crd', fmt(V, V.idx2crd(c.idx, V.parseValue(c.shape))), ref.value);
      } else if (c.op === 'crd2idx') {
        const L = parseExact(V, c.a);
        check(c.id, 'crd2idx', fmt(V, V.crd2idx(toCrd(c.crd), L.shape, L.stride)), ref.value);
      } else {
        throw new Error(`run.js does not know op "${c.op}"`);
      }
    });
  }
}

for (const name of ['gemm', 'warpgroup_gemm']) if (section(name)) {
  for (const c of CASES[name]) {
    const ref = refFor(name, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      if (ref.error) {
        let rejected = false;
        try { V.gemmCompute(c.mma, c.a, c.b, c.c, c.d); } catch (_) { rejected = true; }
        check(c.id, 'rejected by CuTeDSL and JS', rejected, true);
        return;
      }
      const r = V.gemmCompute(c.mma, c.a, c.b, c.c, c.d);
      check(c.id, 'dispatch', r.dispatch, ref.dispatch);
      check(c.id, 'M/N/K', [r.M,r.N,r.K], ref.mnk);
      check(c.id, 'warps', r.mma.tiled.warps, ref.warps);
      check(c.id, 'permutation tile', r.mma.tiled.tileMNK, ref.tile_mnk);
      const dimensions = V.gemmResultDimensions(r);
      check(c.id, 'per-invocation scalar dimensions', dimensions.tiled, ref.base_mnk);
      check(c.id, 'GEMM dimensions in invocation units', dimensions.gemm, ref.mnk);
      check(c.id, 'final scalar dimensions', dimensions.final, ref.final_mnk);
      for (const key of ['a','b','c','d']) checkLayout(`${c.id}/${key}`, r[key.toUpperCase()], ref.layouts[key]);
      const canonical = calls => calls.map(call => ['m','n','k','a','b','c','d'].map(key => call[key]));
      check(c.id, 'every invocation and operand scalar offset', JSON.stringify(canonical(r.calls)), JSON.stringify(canonical(ref.calls)));
      // Coverage panes are projections of the oracle's actual operand slices.
      for (const alt of [false,true]) for (const which of ['a','b','c']) {
        const grid = V.gemmCoverageGrid(r, which, alt, r.K - 1);
        const fields = which === 'a' ? ['m','k'] : which === 'b' ? ['n','k'] : ['m','n'];
        const signature = call => fields.map(x => call[x]).join(',');
        const expected = [...new Set(ref.calls.map(signature))].sort();
        const got = grid.cells.map(signature).sort();
        check(`${c.id}/${which}/${alt}`, 'every operand block', JSON.stringify(got), JSON.stringify(expected));
        const active = grid.cells.filter(cell => cell.active);
        const selected = ref.calls.filter(call => call.k === r.K - 1);
        check(`${c.id}/${which}/${alt}`, 'highlighted K contribution',
          JSON.stringify(active.map(signature).sort()), JSON.stringify([...new Set(selected.map(signature))].sort()));
      }
    });
  }
}

if (section('smem_layout')) {
  for (const c of CASES.smem_layout) guard(c.id,()=>{
    const ref=refFor('smem_layout',c.id); if (!ref) return;
    const r=V.smlCompute(c.kind,c.arch,c.layout_enum,c.tiler,c.dtype,c.stages,c.target || '',c.order || '');
    checkLayout(c.id,r.layout,ref.layout);
    check(c.id,'swizzle',`S<${r.sw.B},${r.sw.M},${r.sw.S}>`,ref.swizzle);
    const base=evalAll(V,r.layout,r.layout.size()).map(Number);
    // CuTeDSL's crd2idx on the composed layout applies the swizzle to element offsets.
    const got=base.map(x=>String(V.applySwizzleOffset(x,r.sw)));
    check(c.id,'crd2idx of the composed layout',got.join(','),ref.eval.join(','));
    // The grid draws physical placement: the swizzle acts on byte addresses
    // (it is attached to the SMEM pointer), restated in element units.
    const bytes=r.bits/8;
    const physical=base.map(x=>String(V.applySwizzleOffset(x*bytes,r.sw)/bytes));
    check(c.id,'physical offsets (byte-address swizzle)',base.map(x=>String(V.applySwizzleOffset(x,r.swElem))).join(','),physical.join(','));
  });
}

if (section('domain_offset')) {
  for (const c of CASES.domain_offset) guard(c.id,()=>{
    const ref=refFor('domain_offset',c.id);if (!ref) return;
    const r=V.domainOffsetCompute(c.tensor,c.coord);
    checkLayout(c.id,r.layout,ref.layout);
    check(c.id,'selected grid axes',JSON.stringify(r.selectedGrid),JSON.stringify(ref.selected_grid));
    for (const field of ['initial','delta','shifted']) check(c.id,field,JSON.stringify(r[field]),JSON.stringify(ref[field]));
    const base=evalAll(V,r.layout,r.layout.size());
    const evaluate=iterator=>base.map(value=>r.basis
      ? iterator.map((x,i)=>x+(Number(value.split('|')[i])||0)).join('|')
      : String(Number(value)+iterator));
    check(c.id,'every original point',evaluate(r.initial).join(';'),ref.before.join(';'));
    check(c.id,'every shifted point',evaluate(r.shifted).join(';'),ref.after.join(';'));
  });
}

if (section('composed_layout')) {
  for (const c of CASES.composed_layout) guard(c.id,()=>{
    const ref=refFor('composed_layout',c.id); if (!ref) return;
    const r=V.clCompute(c.base,c.offset,c.kind,c.inner);
    check(c.id,'size',r.base.size(),ref.size);
    check(c.id,'every base output',JSON.stringify(r.plain),JSON.stringify(ref.plain));
    check(c.id,'every composed output',JSON.stringify(r.values),JSON.stringify(ref.values));
  });
}

if (section('index')) {
  for (const c of CASES.index) {
    const ref = refFor('index', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const r = V.idxComputeIndex(c.a, c.index);
      checkLayout(c.id, r.layout, ref.layout);
      check(c.id, 'offset', r.offset, ref.offset);
    });
  }
}

runLayoutOps('layout_ops', false);
runLayoutOps('basis_ops', true);

// ═══════════════════════════════════════════════════════
//  2. make_layout_tv  (the make_tiled_copy_tv tab's derivation)
// ═══════════════════════════════════════════════════════

if (section('make_layout_tv')) {
  for (const c of CASES.make_layout_tv) {
    const ref = refFor('make_layout_tv', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const thr = parseExact(V, c.thr), val = parseExact(V, c.val);
      const { tiler_mn, layout_tv } = V.make_layout_tv(thr, val);
      check(c.id, 'tiler_mn', fmt(V, tiler_mn), ref.tiler_mn);
      checkLayout(c.id, layout_tv, ref.layout_tv);
      // The tab shows what make_tiled_copy_tv would build; CuTe's TiledCopy must
      // agree with the raw derivation, and the tiler is printed as a Tiler
      // (`(16:1, 64:1)`) rather than a shape.
      check(c.id, 'TiledCopy layout_tv', fmt(V, layout_tv), ref.tiled_copy_layout_tv);
      const tilerAsTiler = '(' + tiler_mn.map(e => `${e}:1`).join(',') + ')';
      check(c.id, 'TiledCopy tiler_mn', tilerAsTiler, ref.tiled_copy_tiler_mn);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  3. make_tiled_copy  (the primitive constructor)
//
//  CuTe stores (layout_tv, Tiler_MN) verbatim, so what is under test here is
//  the tab's READING of them: mtcParseTiler must recover the same tiler CuTe
//  reports, and parseLayout the same layout_tv.
// ═══════════════════════════════════════════════════════

if (section('make_tiled_copy')) {
  for (const c of CASES.make_tiled_copy) {
    const ref = refFor('make_tiled_copy', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const tv = parseExact(V, c.tv);
      check(c.id, 'layout_tv', fmt(V, tv), ref.layout_tv);
      const tiler = V.mtcParseTiler(c.tiler);
      const asTiler = '(' + tiler.extents.map((e, i) =>
        `${e}:${tiler.strides[i] === null ? 1 : tiler.strides[i]}`).join(',') + ')';
      check(c.id, 'tiler_mn', asTiler, ref.tiler_mn);
      check(c.id, 'atom num_val', c.bits / V.DTYPE_BITS[c.dtype], ref.atom_num_val);
      // layout_tv(tid, vid) -> flat index into the tile is what the whole
      // visualization is built on, so check it pointwise.
      const got = evalAll(V, tv, ref.eval.length);
      const bad = got.findIndex((x, i) => x !== ref.eval[i]);
      if (bad === -1) results.pass++;
      else check(c.id, `layout_tv eval[${bad}]`, got[bad], ref.eval[bad]);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  3b. make_tiled_copy / make_tiled_copy_tv over a warp-collective atom
//
//  layout_tv is the register side; the address side is derived from the
//  ldmatrix / stmatrix atom's own maps. Both tiled side maps, and the decoded
//  URL that partition_S/D and retile consume, must match CuTeDSL pointwise.
// ═══════════════════════════════════════════════════════

if (section('warp_tiled_copy')) {
  for (const c of CASES.warp_tiled_copy) {
    const ref = refFor('warp_tiled_copy', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const atom = V.mcabCopyAtom(c.copy_op, c.dtype, c.num_matrices, c.transpose, 0);
      let tv, tile, url;
      const nm = String(c.num_matrices), tr = c.transpose ? '1' : '0';
      if (c.ctor === 'tv') {
        ({ layout_tv: tv, tiler_mn: tile } = V.make_layout_tv(parseExact(V, c.thr), parseExact(V, c.val)));
        url = ['make_tiled_copy_tv', c.copy_op, 128, c.dtype, c.thr, c.val, nm, tr];
      } else {
        tv = parseExact(V, c.tv);
        tile = V.mtcParseTiler(c.tiler).extents;
        url = ['make_tiled_copy', c.copy_op, 128, c.dtype, c.tv, c.tiler, nm, tr];
      }
      check(c.id, 'tiler_mn', '(' + tile.map(e => `${e}:1`).join(',') + ')', ref.tiler_mn);
      checkLayout(`${c.id}/tv`, tv, ref.tv);
      const w = V.mtcComputeWarpTiledCopy(atom, tv, tile);
      checkLayout(`${c.id}/src`, w.src, ref.src);
      checkLayout(`${c.id}/dst`, w.dst, ref.dst);
      const decoded = V.mtcDecodeURL({ feature: url[0], inputs: url.slice(1).map(String) });
      for (const side of ['src', 'dst']) checkLayout(`${c.id}/url ${side}`, decoded[side], ref[side]);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  3c. tcgen05.make_tmem_copy  (tmcComputeCopy)
//
//  The port of make_cotiled_copy with the TMEM atom map. Beyond the TiledCopy
//  layouts, every thread's register-side partition of the identity tensor is
//  checked cell by cell: that is what the tab's two grids draw.
// ═══════════════════════════════════════════════════════

if (section('tmem_copy')) {
  for (const c of CASES.tmem_copy) {
    const ref = refFor('tmem_copy', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const opKey = `tmem_${c.op.slice(0, 2).toLowerCase()}${c.op.slice(2)}`;
      const atom = V.tmcAtom(opKey, c.dtype, c.repeat);
      const data = parseExact(V, c.tensor);
      if (ref.rejected) {
        let msg = '';
        try { V.tmcComputeCopy(atom, data); } catch (e) { msg = e.message; }
        check(c.id, 'rejected like CuTe', /does not exist in the DataLayout/.test(msg), true);
        return;
      }
      const r = V.tmcComputeCopy(atom, data);
      check(c.id, 'tiler_mn', '(' + r.tiler.map(L => fmt(V, L)).join(',') + ')', ref.tiler_mn);
      checkLayout(`${c.id}/tv`, r.tv, ref.tv);
      checkLayout(`${c.id}/src`, r.src, ref.src);
      checkLayout(`${c.id}/dst`, r.dst, ref.dst);
      // Thread t's register v holds coordinate base(t) + partition(v).
      const part = ref.reg_partition.eval.map(s => String(s).split('|').map(Number));
      check(c.id, 'threads', r.perThread.length, ref.reg_bases.length);
      check(c.id, 'values per thread', r.fragSize, part.length);
      let bad = null;
      for (let t = 0; t < ref.reg_bases.length && !bad; t++) {
        const [bm, bn] = ref.reg_bases[t].split('|').map(Number);
        for (let v = 0; v < part.length; v++) {
          const want = [bm + part[v][0], bn + part[v][1]], got = r.perThread[t][v];
          if (got[0] !== want[0] || got[1] !== want[1]) { bad = `T${t} V${v}: got (${got}) want (${want})`; break; }
        }
      }
      check(c.id, 'every register holds CuTe\'s coordinate', bad, null);
      // Each warp issues a whole number of instructions; one gives each thread regValues registers.
      check(c.id, 'whole instructions per warp', Number.isInteger(r.instructions) && r.instructions >= 1, true);
      check(c.id, 'instructions x registers per instruction', r.instructions * atom.regValues, part.length);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  4. make_copy_atom  (DTYPE_BITS and the ValLayout it implies)
// ═══════════════════════════════════════════════════════

if (section('copy_atom')) {
  for (const c of CASES.copy_atom) {
    const ref = refFor('copy_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const elemBits = V.DTYPE_BITS[c.dtype];
      if (!elemBits) throw new Error(`DTYPE_BITS has no entry for "${c.dtype}"`);
      const numVal = c.bits / elemBits;
      check(c.id, 'num_val', numVal, ref.num_val);
      // Both current Ops have ValLayoutSrc == ValLayoutDst == (1, N):(0, 1).
      check(c.id, 'layout_src_tv', `(1,${numVal}):(0,1)`, ref.layout_src_tv);
      check(c.id, 'layout_dst_tv', `(1,${numVal}):(0,1)`, ref.layout_dst_tv);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  4b. make_copy_atom(warp.LdMatrix8x8x16bOp(...))  (mcaLdmatrixAtom)
// ═══════════════════════════════════════════════════════

if (section('ldmatrix_atom')) {
  for (const c of CASES.ldmatrix_atom) {
    const ref = refFor('ldmatrix_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const elemBits = V.DTYPE_BITS[c.dtype];
      if (!elemBits) throw new Error(`DTYPE_BITS has no entry for "${c.dtype}"`);
      const opKey = c.op || 'ldsm8x8x16b';
      const a = V.mcaLdmatrixAtom(opKey, elemBits, c.num_matrices, !!c.transpose);
      check(c.id, 'thr_id', fmt(V, new V.Layout(a.thrId.shape, a.thrId.stride)), ref.thr_id);
      checkLayout(`${c.id}/src`, new V.Layout(a.src.shape, a.src.stride), ref.src);
      checkLayout(`${c.id}/dst`, new V.Layout(a.dst.shape, a.dst.stride), ref.dst);

      // The grid the tab draws must be exactly the atom's codomain -- both
      // panes are placed into `tile`, so a tile that is bigger or smaller than
      // cosize would draw empty cells or silently wrap.
      const [M, N] = a.tile.shape;
      check(c.id, 'tile_cells', M * N, ref.src.cosize);
      check(c.id, 'tile_cells_dst', M * N, ref.dst.cosize);

      // The stride-0 broadcast: an Op consumes (matrixBytes/16)*num_matrices of
      // the 32 lanes, so size exceeds cosize by exactly 32/liveLanes. liveLanes
      // is also the tile's row count -- one lane addresses one 16 B row.
      const spec = V.MCA_LDSM_SPECS[opKey];
      check(c.id, 'live_lanes', a.liveLanes,
            (spec.matrixBytes / 16) * c.num_matrices);
      check(c.id, 'live_lanes_eq_rows', a.liveLanes, M);
      // On the ADDRESS side: SRC for ldmatrix, DST for stmatrix.
      check(c.id, 'address_broadcast', ref[a.addrSide].size / ref[a.addrSide].cosize, 32 / a.liveLanes);

      // The Op's own parameter domains, as __post_init__ enforces them. A tab
      // that offered an out-of-domain num_matrices would only produce errors.
      check(c.id, 'num_matrices_legal', spec.numMatrices.includes(c.num_matrices), true);
      if (spec.transpose === 'required') check(c.id, 'transpose_forced', c.transpose, true);
      if (c.unpack_bits !== undefined)
        check(c.id, 'unpack_bits_legal', !!spec.unpackBits, true);
    });
  }
}

// tcgen05 TMEM load/store atoms (mcaTmemAtom): both layouts, every point.
if (section('tmem_atom')) {
  for (const c of CASES.tmem_atom) {
    const ref = refFor('tmem_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const a = V.mcaTmemAtom(c.shape, V.DTYPE_BITS[c.dtype], c.repeat, c.store);
      check(c.id, 'thr_id', fmt(V, new V.Layout(a.thrId.shape, a.thrId.stride)), ref.thr_id);
      checkLayout(`${c.id}/src`, new V.Layout(a.src.shape, a.src.stride), ref.src);
      checkLayout(`${c.id}/dst`, new V.Layout(a.dst.shape, a.dst.stride), ref.dst);
      // The drawn block is the atom's whole codomain on both sides.
      check(c.id, 'tile_cells', a.lanes * a.cols, ref.src.cosize);
      check(c.id, 'tile_cells_dst', a.lanes * a.cols, ref.dst.cosize);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  4c. make_mma_atom(warp.Mma*Op(...))  (mmaWarpAtom)
// ═══════════════════════════════════════════════════════

if (section('warpgroup_mma_atom')) {
  // Every constructor still runs and checks its traits. Evaluate an identical
  // actual shape/stride against an identical interned oracle only once.
  const evaluated = new Set();
  const checkTrait = (id, part, refKey) => {
    const signature = JSON.stringify([part.shape, part.stride, refKey]);
    checkLayout(id, new V.Layout(part.shape, part.stride), REF.warpgroup_mma_atom._layouts[refKey],
      {points: !evaluated.has(signature)});
    evaluated.add(signature);
  };
  for (const c of CASES.warpgroup_mma_atom) {
    const ref = refFor('warpgroup_mma_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const a = V.mmaWarpgroupAtom(c.op,c.ab_dtype,c.acc_dtype,c.k,c.n,c.a_src,c.a_major,c.b_major,c.b_dtype);
      check(c.id, 'thr_id', fmt(V, new V.Layout(a.thrId.shape,a.thrId.stride)), ref.thr_id);
      check(c.id, 'shape_mnk', `(${a.shapeMNK.join(',')})`, ref.shape_mnk);
      for (const name of ['A','B','C']) {
        const part = a[name];
        const layoutRef = REF.warpgroup_mma_atom._layouts[ref[name]];
        checkTrait(`${c.id}/${name}`, part, ref[name]);
        if (part.space === 'SMEM') {
          checkTrait(`${c.id}/${name}/logical values`, {shape: part.shape[1], stride: part.stride[1]}, ref[name+'_values']);
          check(c.id, `${name} broadcasts across threads`, part.stride[0], 0);
        }
        check(c.id, `${name} tile coverage`, part.tile.shape[0]*part.tile.shape[1], layoutRef.cosize);
      }
    });
  }
}

if (section('tcgen05_mma_atom')) {
  // The thread mode is the CTA of a pair. Layouts are interned in the oracle;
  // each distinct one is evaluated pointwise once.
  const evaluated = new Set();
  for (const c of CASES.tcgen05_mma_atom) {
    const ref = refFor('tcgen05_mma_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const a = V.mmaTcgen05Atom(c.op, c.ab_dtype, c.acc_dtype, c.k, c.n, c.a_src, c.a_major, c.b_major,
                                 c.b_dtype, c.m, c.cta_group);
      check(c.id, 'thr_id', fmt(V, new V.Layout(a.thrId.shape, a.thrId.stride)), ref.thr_id);
      check(c.id, 'shape_mnk', `(${a.shapeMNK.join(',')})`, ref.shape_mnk);
      for (const name of ['A', 'B', 'C']) {
        const part = a[name], layoutRef = REF.tcgen05_mma_atom._layouts[ref[name]];
        checkLayout(`${c.id}/${name}`, new V.Layout(part.shape, part.stride), layoutRef,
                    {points: !evaluated.has(ref[name])});
        evaluated.add(ref[name]);
        // Every cell of the operand tile is owned exactly once: no broadcast.
        check(c.id, `${name} tile coverage`, part.tile.shape[0] * part.tile.shape[1], layoutRef.cosize);
        check(c.id, `${name} is a bijection`, layoutRef.size, layoutRef.cosize);
      }
      // The URL round trip the tab uses decodes to the same atom.
      const inputs = [c.op, c.op === 'tc_tf32' ? 'na' : c.ab_dtype, c.op === 'tc_tf32' ? 'na' : c.acc_dtype,
                      String(c.k), String(c.n), c.a_src, c.a_major, c.b_major,
                      c.op === 'tc_tf32' ? 'na' : c.b_dtype, String(c.m), String(c.cta_group)];
      check(c.id, 'URL decode', V.mmaDecodeAtomInputs(inputs, {tcgen05: true}).atom.C.str, a.C.str);
    });
  }
}

if (section('tcgen05_mma_atom')) {
  // tcgen05: each case is decoded from its make_mma_atom URL fields, so the
  // URL arity and the Op domain are exercised with the layouts. Interned
  // oracle layouts are evaluated pointwise once per distinct (layout, record).
  const layouts = (REF.tcgen05_mma_atom || {})._layouts || {};
  const evaluated = new Set();
  for (const c of CASES.tcgen05_mma_atom || []) {
    const ref = refFor('tcgen05_mma_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const a = V.mmaDecodeAtomInputs(c.atom, {tcgen05: true}).atom;
      check(c.id, 'thr_id', fmt(V, new V.Layout(a.thrId.shape, a.thrId.stride)), ref.thr_id);
      check(c.id, 'shape_mnk', `(${a.shapeMNK.join(',')})`, ref.shape_mnk);
      check(c.id, 'A space', a.A.space, c.a_src);
      for (const name of ['A', 'B', 'C']) {
        const part = a[name], layoutRef = layouts[ref[name]];
        if (!layoutRef) { check(c.id, `${name} interned`, 'missing', ref[name]); continue; }
        const sig = ref[name];
        checkLayout(`${c.id}/${name}`, new V.Layout(part.shape, part.stride), layoutRef, {points: !evaluated.has(sig)});
        evaluated.add(sig);
        check(c.id, `${name} tile coverage`, part.tile.shape[0] * part.tile.shape[1], layoutRef.cosize);
      }
    });
  }
}

if (section('mma_atom')) {
  const seen = new Map();   // layout triple -> the `op|K` that produced it
  for (const c of CASES.mma_atom) {
    const ref = refFor('mma_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const a = V.mmaWarpAtom(c.op, c.k);
      check(c.id, 'thr_id', fmt(V, new V.Layout(a.thrId.shape, a.thrId.stride)), ref.thr_id);
      check(c.id, 'shape_mnk', `(${a.shapeMNK.join(',')})`, ref.shape_mnk);
      for (const name of ['A', 'B', 'C']) {
        const L = new V.Layout(a[name].shape, a[name].stride);
        checkLayout(`${c.id}/${name}`, L, ref[name]);
        // Each operand is drawn over the tile the tab derives from shape_mnk --
        // A over (M,K), B over (N,K), C over (M,N). All three must be
        // BIJECTIONS onto it: an MMA atom has no broadcast, so a size or cosize
        // that misses the tile would mean the grid is the wrong shape.
        const cells = a[name].tile.shape[0] * a[name].tile.shape[1];
        check(`${c.id}/${name}`, 'tile_cells', cells, ref[name].size);
        check(`${c.id}/${name}`, 'tile_is_cosize', cells, ref[name].cosize);
      }
      // The tab's load-bearing claim: the layouts depend ONLY on (op, K).
      // Any two cases sharing that key must agree whatever their dtypes are.
      const key = `${c.op}|${c.k}`;
      const triple = `${ref.A.str} ${ref.B.str} ${ref.C.str}`;
      if (seen.has(key)) check(c.id, `layouts independent of dtype (vs ${seen.get(key).id})`,
                               triple, seen.get(key).triple);
      else seen.set(key, { id: c.id, triple });
      // C never varies at all -- not with K, not with acc_dtype.
      check(c.id, 'C is the universal 16x8 accumulator', ref.C.str, V.MMA_C_LAYOUT);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  4d. make_tiled_mma(atom, atom_layout_mnk, permutation_mnk)
//      (mtmComputeTiledMma)
// ═══════════════════════════════════════════════════════

/** The (thread, value) -> tile map of one operand, in the same form
 *  gen_reference.py reads off `partition_X`: one comma-joined list of flat
 *  col-major tile offsets per thread, threads joined by ';'.
 *
 *  This is the whole content of the tab -- the grids are just this map drawn --
 *  so it is the thing worth diffing, rather than a printed layout string that
 *  two different maps could share. */
function mtmFragString(opnd, threadStep = 1) {
  const nT = V.product(opnd.thr.shape), nV = V.product(opnd.val.shape);
  const rows = [];
  for (let t = 0; t < nT; t += threadStep) {
    const base = opnd.thr.call(t);
    const vals = [];
    for (let v = 0; v < nV; v++) vals.push(base + opnd.val.call(v));
    rows.push(vals.join(','));
  }
  return rows.join(';');
}

if (section('warpgroup_tiled_mma')) {
  for (const c of CASES.warpgroup_tiled_mma) {
    const ref = refFor('warpgroup_tiled_mma',c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const atom = V.mmaWarpgroupAtom(c.op,c.ab_dtype,c.acc_dtype,c.k,c.n,c.a_src,c.a_major,c.b_major,c.b_dtype);
      const r = V.mtmComputeTiledMma(atom,V.mtmParseAtomLayout(c.atom_layout),V.mtmParsePerm(c.perm));
      check(c.id,'thread layout',fmt(V,r.thrVmnk),ref.thr_layout_vmnk);
      check(c.id,'tile MNK',r.tileMNK,ref.tile_mnk);
      check(c.id,'threads per atom',r.atomThreads,128);
      check(c.id,'physical warp count',r.warps,r.atomGroups*4);
      for (const key of ['A','B','C']) {
        const operand = r[key], smem = operand.space === 'SMEM';
        if (key !== 'C' || r.atomLayoutMNK[1] === 1 || r.atomLayoutMNK[2] === 1)
          check(c.id,key+' TV',fmt(V,operand.tv),ref['tv_'+key]);
        check(c.id,key+' every partition value',mtmFragString(operand,smem ? 128 : 1),ref['frag_'+key]);
        if (smem) checkLayout(c.id+'/'+key+'/broadcast threads',operand.thr,ref['threads_'+key]);
        const grid = V.mtmOperandGrid(operand);
        check(c.id,key+' all cells covered',grid.every(row=>row.every(cell=>cell.entries.length>0)),true);
      }
    });
  }
}

if (section('tiled_mma')) {
  for (const c of CASES.tiled_mma) {
    const ref = refFor('tiled_mma', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const atom = V.mmaWarpAtom(c.op, c.k);
      const atomLayout = V.mtmParseAtomLayout(c.atom_layout);
      const perm = V.mtmParsePerm(c.perm === null ? '' : c.perm);
      const r = V.mtmComputeTiledMma(atom, atomLayout, perm);

      check(c.id, 'thr_layout_vmnk', fmt(V, r.thrVmnk), ref.thr_layout_vmnk);
      check(c.id, 'tile_mnk', `[${r.tileMNK.join(',')}]`, `[${ref.tile_mnk.join(',')}]`);
      // The tile each operand is drawn over must be the (M,K)/(N,K)/(M,N) slice
      // of tile_mnk -- a grid of the wrong shape is exactly the failure a
      // layout string alone would not reveal.
      const [tm, tn, tk] = ref.tile_mnk;
      check(c.id, 'A tile', `${r.A.tile[0]}x${r.A.tile[1]}`, `${tm}x${tk}`);
      check(c.id, 'B tile', `${r.B.tile[0]}x${r.B.tile[1]}`, `${tn}x${tk}`);
      check(c.id, 'C tile', `${r.C.tile[0]}x${r.C.tile[1]}`, `${tm}x${tn}`);

      // The pointwise check, against partition_A/B/C.
      for (const name of ['A', 'B', 'C'])
        check(`${c.id}/${name}`, 'fragment (partition_' + name + ')',
              mtmFragString(r[name]), ref['frag_' + name]);

      // A and B additionally agree with the DSL's own tiled accessors,
      // character for character. C does too EXCEPT when atom_layout_mnk has
      // both aN > 1 and aK > 1: `get_layoutC_TV` (mma_atom.hpp:399) lacks the
      // stride-0 `atile` step its A and B siblings have, so the K factor
      // extends ThrN's mode instead of becoming a mode of its own, and the
      // result contradicts its own partition_C. Pinning the condition rather
      // than skipping C outright is what keeps the divergence a known boundary
      // instead of a blanket exemption.
      check(c.id, 'tv_layout_A_tiled', fmt(V, r.A.tv), ref.tv_A);
      check(c.id, 'tv_layout_B_tiled', fmt(V, r.B.tv), ref.tv_B);
      const [, aN, aK] = r.atomLayoutMNK;
      if (aN === 1 || aK === 1)
        check(c.id, 'tv_layout_C_tiled', fmt(V, r.C.tv), ref.tv_C);
      else
        check(c.id, 'tv_layout_C_tiled diverges from the DSL accessor',
              fmt(V, r.C.tv) !== ref.tv_C, true);
    });
  }
}

// make_tiled_copy_A/B/C: constructor, atom traits, and every tiled SRC/DST point.
for (const name of ['make_tiled_copy_ab', 'warpgroup_make_tiled_copy_ab']) if (section(name)) {
  for (const c of CASES[name]) {
    const ref = refFor(name, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const mmaAtom = mmaAtomOf(c);
      const mma = V.mtmComputeTiledMma(mmaAtom,
        V.mtmParseAtomLayout(c.atom_layout), V.mtmParsePerm(c.perm || ''));
      const dtype = c.copy_dtype || (c.atom ? mmaAtom.dtypes[c.operand] : c.operand === 'C' ? c.acc_dtype : c.ab_dtype);
      const atom = V.mcabCopyAtom(c.copy_op, dtype, c.num_matrices, c.transpose, c.bits);
      if (ref.descriptor) {
        // CuTeDSL builds a degenerate copy for a descriptor operand: every
        // thread of a warpgroup receives the whole tile. The tab refuses it.
        check(c.id, 'CuTeDSL TiledCopy broadcasts across the warpgroup', ref.warpgroup_broadcast, true);
        let rejected = false;
        try { V.mcabComputeTiledCopy(mma, c.operand, atom); } catch (_) { rejected = true; }
        check(c.id, 'descriptor operand rejected by the tab', rejected, true);
        return;
      }
      if (c.operand === 'C' && mma.atomLayoutMNK[1] > 1 && mma.atomLayoutMNK[2] > 1) {
        // get_layoutC_TV diverges from partition_C here (see tiled_mma); the
        // CuTeDSL TiledCopy inherits it, so the tab refuses rather than draw it.
        check(c.id, 'CuTeDSL C TiledCopy diverges from partition_C', V.formatLayoutStr(mma.C.tv.shape, mma.C.tv.stride) !== ref.mma_tv.layout, true);
        let rejected = false;
        try { V.mcabComputeTiledCopy(mma, c.operand, atom); } catch (_) { rejected = true; }
        check(c.id, 'N and K split C rejected by the tab', rejected, true);
        return;
      }
      const r = V.mcabComputeTiledCopy(mma, c.operand, atom);
      check(c.id, 'tile', r.tile.join(','), ref.tile.join(','));
      check(c.id, 'tiler_mn', `(${r.tile.map(n => `${n}:1`).join(',')})`, ref.tiler_mn);
      checkLayout(`${c.id}/atom_src`, atom.src, ref.atom_src);
      checkLayout(`${c.id}/atom_dst`, atom.dst, ref.atom_dst);
      for (const side of ['tv', 'src', 'dst']) checkLayout(`${c.id}/${side}`, r[side], ref[side]);
      checkLayout(`${c.id}/mma_tv`, r.mmaOperand.tv, ref.mma_tv);
      // This comparison covers the grids' axis convention and thread/value
      // flattening independently of the textual layouts.
      for (const side of ['src', 'dst']) {
        const grid = V.mcabSideGrid(r, side);
        const L = r[side], nT = V.product(L.shape[0]), nV = V.product(L.shape[1]);
        const oracle = ref[side].eval;
        let valid = true, entries = 0;
        for (let m = 0; m < r.tile[0]; m++) for (let n = 0; n < r.tile[1]; n++) {
          if (!grid[m][n].entries.length) valid = false;
          for (const e of grid[m][n].entries) {
            entries++;
            if (Number(oracle[e.t + nT * e.v]) !== m + r.tile[0] * n) valid = false;
            if (side === (atom.addrSide || 'src') && atom.threads === 32 && e.t % 32 >= atom.liveLanes) valid = false;
          }
        }
        const active = side === (atom.addrSide || 'src') && atom.threads === 32 ? atom.liveLanes / 32 : 1;
        check(c.id, `${side} grid follows oracle with no holes`, valid, true);
        check(c.id, `${side} grid entries`, entries, nT * nV * active);
      }
    });
  }
}

// ═══════════════════════════════════════════════════════
//  5. make_tiled_tma_atom  (tmaComputeAtom)
// ═══════════════════════════════════════════════════════

/** Build tmaComputeAtom's cfg exactly as renderMakeTiledTmaAtom does. */
function tmaCfg(c) {
  const elemBits = V.DTYPE_BITS[c.dtype];
  const gp = V.parseLayout(c.gmem);
  const sm = V.tmaParseSmemField(c.smem);
  const sw = c.swizzle === 'none' ? null : V.parseSwizzleSpec(c.swizzle);
  const swInfo = V.tmaSwizzleInfo(sm.sw || sw, elemBits);
  const sp = V.parseLayout(sm.layoutStr);
  const tiler = V.mtcParseTiler(c.tiler);
  return {
    cfg: {
      gShape: gp.shape.slice(), gStride: gp.stride.slice(), elemBits, swInfo,
      sFlatShape: V.flatten(sp.shape), sFlatStride: V.flatten(sp.stride),
      tiler: { extents: tiler.extents,
               strides: tiler.strides.map(s => (s === null ? 1 : parseInt(s, 10))) },
    },
    elemBits, gShape: gp.shape.slice(),
  };
}

if (section('tma_atom')) {
  for (const c of CASES.tma_atom) {
    const ref = refFor('tma_atom', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const { cfg, gShape } = tmaCfg(c);
      const a = V.tmaComputeAtom(cfg);
      // The atom presents as (1, boxSize) values: the box CuTe inferred is
      // exactly the number of elements one TMA instruction moves.
      check(c.id, 'box size (atom num_val)', a.boxSize, ref.num_val);
      check(c.id, 'num_bits_per_tma', a.numBitsPerTma, ref.num_bits);
      check(c.id, 'layout_src_tv', `(1,${a.boxSize}):(0,1)`, ref.layout_src_tv);
      // The returned TMA coordinate tensor -- basis strides and all.
      check(c.id, 'tma tensor',
            V.formatLayoutStr(gShape, a.tmaTensorStride).replace(/\s+/g, ''),
            ref.tma_tensor);
      // Any host-assert violation the tab reports is a claim about CuTe's own
      // preconditions; a case CuTe accepted must not be flagged as an error --
      // unless the case is marked `hw_invalid`: CuTe accepts it, but the GPU
      // does not (tests/gpu_check.py --tma checks that it really fails). Those
      // must be flagged, so the tab's hardware diagnostics are tested both ways.
      const errs = a.issues.filter(i => i.level === 'error');
      if (c.hw_invalid)
        check(c.id, `hardware failure (${c.hw_invalid}) is flagged`, errs.length > 0, true);
      else
        check(c.id, 'error-level issues on a case CuTe accepted',
              errs.map(i => i.text).join(' | ') || 'none', 'none');
    });
  }
}

// ═══════════════════════════════════════════════════════
//  6. tma_partition  (tpComputePartition)
// ═══════════════════════════════════════════════════════

/** CuTeDSL prints an SMEM tensor's composed layout with its swizzle prefix
 *  (`S<3,4,3> o 0 o (...)`). tpComputePartition works on the non-swizzled
 *  portion -- which is what CuTe does too, via get_nonswizzle_portion -- so the
 *  prefix is stripped before comparing. */
function stripSwizzlePrefix(s) {
  return s.replace(/^S<\d+,\d+,\d+>o\d+o/, '');
}

if (section('tma_partition')) {
  for (const c of CASES.tma_partition) {
    const ref = refFor('tma_partition', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      // Feed the JS side the tensors CuTe itself produced, in the pre-grouped
      // form the tab asks the user for.
      const sp = V.parseLayout(stripSwizzlePrefix(ref.smem_grouped));
      const gp = V.parseLayout(ref.gmem_grouped, { basis: true });
      const P = V.tpComputePartition(sp, gp, ref.num_val);
      check(c.id, 'tAsA', P.sPartStr.replace(/\s+/g, ''), stripSwizzlePrefix(ref.tAsA));
      check(c.id, 'tAgA', P.gPartStr.replace(/\s+/g, ''), ref.tAgA);
      check(c.id, 'iterations', P.iters, P.tileSize / ref.num_val);
      // The tab's hardware warning fires exactly on the passes the GPU rejects
      // (`hw_invalid`, confirmed by tests/gpu_check.py --tma).
      check(c.id, 'hardware warning iff hw_invalid',
            V.tpHardwareIssues(ref.num_val, V.DTYPE_BITS[c.dtype], P.iters).length > 0, !!c.hw_invalid);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  7. local_tile  (ltComputeLocalTile)
//
//  The inputs are the raw strings the tab's four fields take, so the tiler and
//  coord conventions are under test alongside the algebra.
// ═══════════════════════════════════════════════════════

/** Layout, plus the tile's POSITION in A -- which is not in the layout, because
 *  a layout structurally cannot carry a constant. An ordinary tensor keeps it as
 *  an integer offset; a coordinate (basis-strided) tensor keeps it as the origin
 *  coordinate, since there is no 1-D offset to hold. */
function checkLocalTile(id, r, ref) {
  checkLayout(id, r.resultLayout, ref);
  if (r.originCrd) check(id, 'origin', `(${r.originCrd.join(',')})`, `(${ref.origin.join(',')})`);
  else check(id, 'offset', r.baseOffset || 0, ref.offset);
}

if (section('local_tile')) {
  for (const c of CASES.local_tile) {
    const ref = refFor('local_tile', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const r = V.ltComputeLocalTile(c.a, c.tiler, c.coord, c.proj || '');
      checkLocalTile(c.id, r, ref);
      if (!c.equiv) return;
      // proj is DEFINED as dice(proj, tiler) / dice(proj, coord) and nothing
      // else (tensor_impl.hpp:1049). `equiv` is the same call with the dicing
      // done by hand, so this pins the tab's whole implementation of proj: it
      // must land on a result CuTeDSL independently confirms for BOTH forms.
      const e = V.ltComputeLocalTile(c.a, c.equiv.tiler, c.equiv.coord, '');
      checkLocalTile(`${c.id}/equiv`, e, ref.equiv);
      check(c.id, 'proj == dice (layout)', fmt(V, e.resultLayout), fmt(V, r.resultLayout));
      check(c.id, 'proj == dice (position)',
            r.originCrd ? String(r.originCrd) : String(r.baseOffset),
            e.originCrd ? String(e.originCrd) : String(e.baseOffset));
    });
  }
}

// ═══════════════════════════════════════════════════════
//  7b. partition_S / partition_D  (psdComputePartition)
//
//  CuTeDSL exposes only the per-thread slice, never `tidfrg_S`. So the port's
//  tidfrg is pinned INDIRECTLY and completely: run it for every thread and
//  require the layout AND the base offset to match. Those offsets are exactly
//  tidfrg's thread mode, and the layout is its other two modes, so agreeing on
//  all of them leaves nothing of tidfrg unchecked.
// ═══════════════════════════════════════════════════════

for (const name of ['partition_sd', 'warpgroup_partition_sd']) if (section(name)) {
  for (const c of CASES[name]) {
    const ref = refFor(name, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const decoded = c.copy_url ? V.mtcDecodeURL(V.parsePastedKeyParam(c.copy_url)) : null;
      const tv = decoded ? decoded.tv : parseExact(V, c.tv);
      const tiler = decoded ? decoded.tiler : V.psdParseTiler(c.tiler);
      // The tab's tiler parser must recover the same Tiler CuTe reports —
      // `(4:1, 16:2)` is how CuTeDSL prints one, and parseLayout would reject it.
      check(c.id, 'tiler_mn', '(' + tiler.map(l => fmt(V, l)).join(',') + ')', ref.tiler_mn);

      const tensor = parseExact(V, c.tensor);
      const atomNumVal = decoded ? decoded.copyAtom : c.bits / V.DTYPE_BITS[c.dtype];
      const side = c.side || 'S';
      const first = V.psdComputePartition(tv, tiler, tensor, atomNumVal, 0, side);
      checkLayout(c.id, first.partition, ref.layout);

      let badT = -1, badWhat = '', got = '', want = '';
      for (let t = 0; t < ref.offsets.length; t++) {
        const r = V.psdComputePartition(tv, tiler, tensor, atomNumVal, t, side);
        const str = fmt(V, r.partition);
        if (str !== ref.layout.str) { badT = t; badWhat = 'layout'; got = str; want = ref.layout.str; break; }
        if (r.baseOffset !== ref.offsets[t]) {
          badT = t; badWhat = 'offset'; got = r.baseOffset; want = ref.offsets[t]; break;
        }
      }
      if (badT === -1) {
        results.pass++;
        if (VERBOSE) console.log(`  ${C.green}ok${C.off} ${c.id} ${C.dim}all ${ref.offsets.length} threads${C.off}`);
      } else {
        check(c.id, `T${badT} ${badWhat}`, got, want);
      }
    });
  }
}

// ═══════════════════════════════════════════════════════
//  7c. partition_A / B / C  (pabcComputePartition)
//
//  Same indirect-but-complete pinning as partition_sd: run every thread and
//  require the layout AND the base offset to match. The permutation cases are
//  the ones that matter — permutation_mnk folds into the returned Rest, flat
//  for a plain multiple and NESTED for a layout, and the printed layout is the
//  only thing that catches either drifting.
// ═══════════════════════════════════════════════════════

for (const name of ['partition_abc', 'warpgroup_partition_abc']) if (section(name)) {
  for (const c of CASES[name]) {
    const ref = refFor(name, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const atom = mmaAtomOf(c);
      const atomLayout = V.mtmParseAtomLayout(c.atom_layout);
      const perm = V.mtmParsePerm(c.perm || '');
      const tensor = parseExact(V, c.tensor);

      const first = V.pabcComputePartition(atom, atomLayout, perm, c.which, tensor, 0);
      check(c.id, 'tile_mnk', `(${first.tileMNK.join(',')})`, `(${ref.tile_mnk.join(',')})`);
      check(c.id, 'thr_layout_vmnk', fmt(V, first.thrLayoutVmnk), ref.thr_layout_vmnk);
      checkLayout(c.id, first.partition, ref.layout);
      // make_fragment_X — CuTeDSL's MmaAtom.make_fragment_A/B/C. Checked
      // here rather than in a section of its own because it is the same call on
      // the same object. No tab draws this; the derivation is kept because it is
      // a real DSL call and the coverage is free once the partition is set up.
      checkLayout(`${c.id}/fragment`, first.fragment, ref.fragment);

      let badT = -1, badWhat = '', got = '', want = '';
      for (let t = 0; t < ref.offsets.length; t++) {
        const r = V.pabcComputePartition(atom, atomLayout, perm, c.which, tensor, t);
        const str = fmt(V, r.partition);
        if (str !== ref.layout.str) { badT = t; badWhat = 'layout'; got = str; want = ref.layout.str; break; }
        if (r.baseOffset !== ref.offsets[t]) {
          badT = t; badWhat = 'offset'; got = r.baseOffset; want = ref.offsets[t]; break;
        }
      }
      if (badT === -1) {
        results.pass++;
        if (VERBOSE) console.log(`  ${C.green}ok${C.off} ${c.id} ${C.dim}all ${ref.offsets.length} threads${C.off}`);
      } else {
        check(c.id, `T${badT} ${badWhat}`, got, want);
      }
    });
  }
}

for (const name of ['partition_shape_abc', 'warpgroup_partition_shape_abc']) if (section(name)) {
  for (const c of CASES[name]) {
    const ref = refFor(name, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const atom = mmaAtomOf(c);
      const atomLayout = V.mtmParseAtomLayout(c.atom_layout);
      const perm = V.mtmParsePerm(c.perm || '');
      const shape = V.pshpParseShape(c.shape).shape;
      if (ref.error) {
        let rejected = false;
        try { V.pshpComputeShape(atom, atomLayout, perm, c.which, shape); } catch (_) { rejected = true; }
        check(c.id, 'rejected by CuTeDSL and JS', rejected, true);
        return;
      }
      const r = V.pshpComputeShape(atom, atomLayout, perm, c.which, shape);
      checkLayout(`${c.id}/input`, r.inputLayout, ref.input);   // make_layout(shape)
      check(c.id, `partition_shape_${c.which}`, r.shapeStr, ref.shape);
      // make_fragment_X(shape): where the strides a shape lacks come from. A
      // WGMMA descriptor operand has none: CuTeDSL rejects a bare shape.
      if (ref.fragment_error) check(c.id, 'no fragment of a shape for a descriptor operand', r.fragment === null && r.descriptor, true);
      else checkLayout(`${c.id}/fragment`, r.fragment, ref.fragment);
    });
  }
}

if (section('retile')) {
  for (const c of CASES.retile) {
    const ref = refFor('retile', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const atomValues = c.op === 'universal' ? c.bits / V.DTYPE_BITS[c.dtype] :
        V.mcabCopyAtom(c.op, c.dtype, c.nm, c.transpose, 16).values;
      check(c.id, 'atom values', atomValues, ref.atom_values);
      const input = parseExact(V, c.input);
      const r = V.rtComputeRetile(parseExact(V, c.tv), c.tile, atomValues, input);
      checkLayout(c.id, r.layout, ref);
      const pack = 32 / (V.DTYPE_BITS[c.dtype] || 8);
      const grid = V.mfragValueGrid({ partition:r.layout, fragment:r.layout, pack });
      check(c.id, 'value cells', grid.cells.length, ref.eval.length);
      for (let i=0; i<grid.cells.length; i++)
        check(c.id, `cell ${i} register`, grid.cells[i].register, Math.floor(Number(ref.eval[i])/pack));
      const footprint = L => Array.from({length:L.size()},(_,i)=>L.call(i)).sort((a,b)=>a-b).join(',');
      check(c.id, 'same storage slots', footprint(r.layout), footprint(input));
    });
  }
}

for (const name of ['make_fragment_abc', 'warpgroup_make_fragment_abc']) if (section(name)) {
  for (const c of CASES[name]) {
    const ref = refFor(name, c.id);
    if (!ref) continue;
    guard(c.id, () => {
      let p = parseExact(V, c.partition);
      if (c.slice) {
        const selected = V.pabcSelectFragment(p, c.auto_slice ? '' : JSON.stringify(c.slice));
        checkLayout(c.id + '/selected', selected.layout, ref.partition);
        check(c.id, 'source slice offset', selected.offset, ref.source_offset);
        p = selected.layout;
      }
      const r = V.mfragCompute(p, c.which, c.atom || [c.op, c.ab || 'na', c.acc || 'na', String(c.k)]);
      checkLayout(c.id, r.fragment, ref);
      if (r.descriptor) {
        // One cell per descriptor, in the fragment's own column-major order.
        const grid = V.mfragDescriptorGrid(r);
        check(c.id, 'descriptor cells', grid.cells.length, ref.eval.length);
        for (let i = 0; i < grid.cells.length; i++) {
          check(c.id, `descriptor ${i} offset`, grid.cells[i].desc, Number(ref.eval[i]));
        }
        // When every Rest stride is a whole number of 128-bit units, a
        // descriptor offset is exactly its block's first SMEM element, recast.
        const factor = 128 / r.bits;
        const restStrides = V.flatten(p.stride.slice(1));
        if (restStrides.every(d => d % factor === 0))
          check(c.id, 'descriptor offsets address their block starts',
            grid.cells.every(cell => cell.source === cell.desc * factor), true);
        return;
      }
      const covered = r.registers.flatMap(reg => reg.slots.filter(Boolean));
      check(c.id, 'register slots', covered.length, p.size());
      for (const slot of covered)
        check(c.id, 'source position', slot.source,
              V.crd2idx(slot.coord, p.shape, p.stride));
      const grid = V.mfragValueGrid(r);
      check(c.id, 'scalar cells', grid.cells.length, ref.eval.length);
      for (let i = 0; i < grid.cells.length; i++) {
        check(c.id, `cell ${i} register`, grid.cells[i].register,
              Math.floor(Number(ref.eval[i]) / r.pack));
        check(c.id, `cell ${i} source`, grid.cells[i].source,
              V.crd2idx(V.unflatten(i, p.shape), p.shape, p.stride));
      }

    });
  }
}

// The two claims make_fragment_X makes good on, as a diff between
// cases rather than an assertion: A's fragment mode order follows the SOURCE's
// majorness, C's ignores it. Each pair differs only in the tensor's strides, so
// a change in either behaviour shows up here and nowhere else.
if (section('partition_abc')) {
  const frag = (id) => (refFor('partition_abc', id) || {}).fragment;
  guard('fragment/order-follows-source', () => {
    const a = frag('A_2x2x1'), b = frag('A_colmajor');
    if (!a || !b) return;
    if (a.str !== b.str) results.pass++;
    else check('fragment/order-follows-source',
               "A's fragment must differ between row- and col-major sources", a.str, 'something else');
  });
  guard('fragment/C-ignores-source', () => {
    const a = frag('C_2x2x1'), b = frag('C_colmajor');
    if (!a || !b) return;
    check('fragment/C-ignores-source', "C's fragment is the same either way", a.str, b.str);
  });
}

// ═══════════════════════════════════════════════════════
//  8. Swizzle  (applySwizzleOffset vs cute::Swizzle<B,M,S>)
// ═══════════════════════════════════════════════════════

if (section('swizzle')) {
  for (const c of CASES.swizzle) {
    const ref = refFor('swizzle', c.id);
    if (!ref) continue;
    guard(c.id, () => {
      const sw = V.parseSwizzleSpec(c.bms);
      if (!sw) throw new Error(`parseSwizzleSpec rejected "${c.bms}"`);
      const L = parseExact(V, c.layout);
      const got = [];
      for (let i = 0; i < ref.plain.length; i++) got.push(L.call(i));
      const badPlain = got.findIndex((x, i) => x !== ref.plain[i]);
      if (badPlain !== -1) {
        check(c.id, `base layout[${badPlain}]`, got[badPlain], ref.plain[badPlain]);
        return;
      }
      const sz = got.map(x => V.applySwizzleOffset(x, sw));
      const bad = sz.findIndex((x, i) => x !== ref.swizzled[i]);
      if (bad === -1) { results.pass++; return; }
      check(c.id, `swizzled[${bad}] (offset ${got[bad]})`, sz[bad], ref.swizzled[bad]);
    });
  }
}

// ═══════════════════════════════════════════════════════
//  9. JS-only unit tests (no CuTeDSL analogue)
// ═══════════════════════════════════════════════════════

if (section('unit')) {
  runUnitTests(V, { check, guard, C, results, setSection: (n) => { currentSection = n; } });
}

// ═══════════════════════════════════════════════════════
//  dom_smoke  (the tabs' render paths, not their math)
// ═══════════════════════════════════════════════════════

if (section('decoding')) {
  require('./decoding').runDecodingTests(V,{check,guard});
}

if (section('dom_smoke')) {
  const r = runDomSmoke({ verbose: VERBOSE, log: (m) => console.log(m) });
  results.pass += r.pass;
  results.fail += r.fail;
  for (const f of r.failures) results.failures.push(`dom_smoke/${f}`);
}

if (section('docs_links')) {
  const r = require('./dom_smoke').runDocsLinks({ verbose: VERBOSE, log: (m) => console.log(m) });
  results.pass += r.pass;
  results.fail += r.fail;
  for (const f of r.failures) results.failures.push(`docs_links/${f}`);
}

if (section('docs_embed')) {
  const r = require('./docs_embed').runDocsEmbedTests();
  results.pass += r.pass; results.fail += r.fail;
  for (const failure of r.failures) { results.failures.push(`docs_embed/${failure}`); console.log(`  FAIL ${failure}`); }
}

if (section('decode_popup')) {
  const r = await require('./decode_popup').runDecodePopupTests();
  results.pass += r.pass; results.fail += r.fail;
  for (const failure of r.failures) { results.failures.push(`decode_popup/${failure}`); console.log(`  FAIL ${failure}`); }
}

if (section('variables')) {
  const r = await require('./variables').runVariablesTests();
  results.pass += r.pass; results.fail += r.fail;
  for (const failure of r.failures) { results.failures.push(`variables/${failure}`); console.log(`  FAIL ${failure}`); }
}

if (section('session')) {
  const r = await require('./session').runSessionTests();
  results.pass += r.pass; results.fail += r.fail;
  for (const failure of r.failures) { results.failures.push(`session/${failure}`); console.log(`  FAIL ${failure}`); }
}

// ═══════════════════════════════════════════════════════

const total = results.pass + results.fail;
finishSectionTiming();
if (TIMINGS) console.log(`\nTotal test time: ${((performance.now() - runStarted) / 1000).toFixed(3)}s`);
console.log(
  `\n${results.fail === 0 ? C.green + 'PASS' : C.red + 'FAIL'}${C.off} ` +
  `${results.pass}/${total} assertions` +
  (results.skip ? `, ${results.skip} cases skipped` : ''));
if (results.fail) {
  console.log(`\n${C.red}${results.fail} failure(s):${C.off}`);
  for (const f of results.failures) console.log('  - ' + f.split('\n')[0]);
}
process.exit(results.fail === 0 ? 0 : 1);

})().catch(e => { console.error(e); process.exit(1); });
